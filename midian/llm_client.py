"""The single place any LLM call goes through. OpenAI-compatible, temperature 0 (or seeded sampling), disk-memoized.

Endpoints: one file per served model under `$RTE_DATA/endpoints.d/` (written lock-free by
cluster/slurm/_register_endpoint.py), merged into `$RTE_DATA/endpoints.json` for the contract.

NFS: `fcntl.flock` can hang indefinitely on a shared network filesystem (it is instant on local disks),
and the env's SQLite 3.50.3 picks a locking style that hits it, so every database opens `nolock=1`.
The memo is therefore SHARDED PER PROCESS: this process writes only its own
`$RTE_DATA/cache/memo_<host>_<pid>.sqlite`, and at startup reads EVERY `*.sqlite` in that directory
into one in-memory dict. No two processes ever write the same file, so the live grid can run one
process per method against the shared cache; a process sees whatever finished before it started.
`python -m midian.llm_client compact` merges the shards between stages.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import socket
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from .config import RTE_DATA, count

ENDPOINTS_PATH = Path(os.environ.get("RTE_ENDPOINTS", RTE_DATA / "endpoints.json"))
ENDPOINT_DIR = Path(os.environ.get("RTE_ENDPOINT_DIR", ENDPOINTS_PATH.parent / "endpoints.d"))
CACHE_DIR = Path(os.environ.get("RTE_LLM_CACHE", RTE_DATA / "cache"))
NOLOCK = os.environ.get("RTE_LLM_CACHE_NOLOCK", "1") == "1"
MAX_RETRIES = count("RTE_LLM_RETRIES", 20)   # ~8 min of capped backoff: survives a registry restore or replica restart

_STATS = {"hits": 0, "misses": 0, "generations": 0, "errors": 0, "retries": 0}
_LOCK = threading.Lock()
_clients: dict[str, object] = {}
_mem: dict[str, str] | None = None      # every shard, read once at startup
_shard: sqlite3.Connection | None = None


class NoEndpointsError(RuntimeError):
    """No vLLM fleet configured — callers degrade with a clear message."""


def served_models() -> list[str]:
    """Model ids actually served (replica aliases "<model>#<job>" collapsed onto their model)."""
    return sorted({k.split("#")[0] for k in endpoints()})


def endpoints() -> dict[str, str]:
    """{model_id: base_url}. The per-model directory wins: it is what each server writes, so it is
    never a stale merge. Re-read every call — servers register as they warm up."""
    files = sorted(ENDPOINT_DIR.glob("*.json")) if ENDPOINT_DIR.is_dir() else []
    eps = {d["model"]: d["url"] for d in (json.loads(p.read_text()) for p in files)}
    if not eps and ENDPOINTS_PATH.exists():
        eps = json.loads(ENDPOINTS_PATH.read_text())
    if not eps and not (ENDPOINT_DIR.is_dir() or ENDPOINTS_PATH.exists()):
        raise NoEndpointsError(f"no vLLM endpoints at {ENDPOINT_DIR} or {ENDPOINTS_PATH}; launch "
                               f"cluster/slurm/serve_fleet.sbatch or set RTE_ENDPOINTS")
    return eps


def model_urls(model: str) -> list[str]:
    """Base URLs serving `model`, replicas ("<model>#<job>") included. NoEndpointsError when none does."""
    eps = endpoints()
    urls = [u for k, u in eps.items() if k == model or k.startswith(model + "#")]
    if not urls:
        raise NoEndpointsError(f"model {model!r} not served; have {sorted(eps)}")
    return urls


def _open(path: Path, readonly: bool = False) -> sqlite3.Connection:
    uri = f"file:{path}?nolock=1" + ("&mode=ro" if readonly else "")
    con = sqlite3.connect(uri if NOLOCK else str(path), uri=NOLOCK, check_same_thread=False,
                          timeout=60.0)
    if not readonly:
        con.execute("PRAGMA journal_mode=TRUNCATE")
        con.execute("CREATE TABLE IF NOT EXISTS memo (k TEXT PRIMARY KEY, v TEXT)")
        con.commit()
    return con


def _mine() -> str:
    """The name of this process's write shard, `memo_<host>_<pid>.sqlite` (pid read at call time, never cached)."""
    return f"memo_{socket.gethostname()}_{os.getpid()}.sqlite"


def _memo() -> tuple[dict, sqlite3.Connection]:
    """(all cached answers, this process's write shard). Every `*.sqlite` in CACHE_DIR is read
    once; only `_mine()` is ever written, so processes never share a writer."""
    global _mem, _shard
    if _mem is None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _mem = {}
        _refresh(force=True)
        _shard = _open(CACHE_DIR / _mine())
    return _mem, _shard


_seen: dict = {}                              # shard file -> last rowid read
_sig: dict = {}                               # shard file -> (size, mtime) when last read
_last_refresh = 0.0
REFRESH_S = 30.0
ENDPOINT_TTL = 20.0                           # seconds a process sticks to one endpoint before re-picking
_lat: dict = {}                               # endpoint url -> EWMA request latency (this process)


def _refresh(force: bool = False) -> None:
    """Pull rows other processes have written since we last looked (rowid > last seen per shard), so
    concurrent grid jobs share generations live instead of only at startup. Cheap; rate-limited."""
    global _last_refresh
    if not force and time.time() - _last_refresh < REFRESH_S:
        return
    _last_refresh = time.time()
    mine = _mine()
    for f in sorted(CACHE_DIR.glob("*.sqlite")):
        if f.name == mine:
            continue
        try:
            st = f.stat()
            sig = (st.st_size, st.st_mtime_ns)
            if _sig.get(f) == sig:
                # unchanged since last read: a stat, not an open (1000s of shards on NFS)
                continue
            con = _open(f, readonly=True)
            rows = con.execute("SELECT rowid, k, v FROM memo WHERE rowid > ?", (_seen.get(f, 0),)).fetchall()
            con.close()
        except (sqlite3.Error, OSError):
            continue                            # not one of ours, or mid-write: next time
        _sig[f] = sig
        if rows:
            _seen[f] = rows[-1][0]
            # a live refresh never replaces an answer this process may have served already (another process can
            # generate the same key concurrently); the startup read keeps the last shard's, as compact() does
            _mem.update((k, v) for _, k, v in rows if force or k not in _mem)


def _bump(field: str, k: int = 1) -> None:
    with _LOCK:
        _STATS[field] += k


def content_key(model: str, messages: Sequence[dict], max_tokens: int,
                prefix: str | None = None) -> str:
    """The memo key: blake2b over the FULL request. Never a signature of the inputs that built the
    prompt -- reword a prompt while keeping such a key and the cache serves an answer that prompt
    never produced (it happened three times: the self-description, the self-rating and the tool
    follow-up). Hashing the content makes any wording change miss the cache automatically.
    `prefix` (a caller's `cache_key`) is prepended to the hash and is therefore part of the key: the same request
    under two prefixes is memoised twice. It is never a substitute for the hash."""
    blob = json.dumps([model, list(messages), int(max_tokens)], sort_keys=True)
    h = hashlib.blake2b(blob.encode(), digest_size=16).hexdigest()
    return f"{prefix}:{h}" if prefix else h


_NO_SYSTEM: frozenset[str] | None = None


def _no_system() -> frozenset[str]:
    """Models whose chat template REJECTS a system message — Gemma-2 answers HTTP 400
    'System role not supported'. Declared by `system_role: false` in configs/models.yaml."""
    global _NO_SYSTEM
    if _NO_SYSTEM is None:
        from .backends.population import ladder
        _NO_SYSTEM = frozenset(m["id"] for m in ladder()["models"] if not m.get("system_role", True))
    return _NO_SYSTEM


def for_model(model: str, messages: Sequence[dict]) -> list[dict]:
    """Fold the system turn into the first user turn for models that reject a system role. The
    memo key is computed from the ORIGINAL messages: it is the same logical request either way."""
    msgs = list(messages)
    if model not in _no_system() or not msgs or msgs[0]["role"] != "system":
        return msgs
    head, rest = msgs[0], msgs[1:]
    if rest and rest[0]["role"] == "user":
        return [{"role": "user", "content": f"{head['content']}\n\n{rest[0]['content']}"}] + rest[1:]
    return [{"role": "user", "content": head["content"]}] + rest


def pick_url(urls: list[str]) -> str:
    """Power of two choices on this process's latency estimates: the faster of two random endpoints. Always taking the
    fastest one made every process herd onto the same replica (2026-09-30: 11k requests queued on one server while
    its peers idled); an unseen endpoint rates 0 and is tried first."""
    return min(random.sample(urls, min(2, len(urls))), key=lambda u: _lat.get(u, 0.0))


def _observe(url: str, seconds: float) -> None:
    """EWMA of request latency per endpoint; failures and timeouts included, so a stuck server stops looking fast."""
    _lat[url] = 0.7 * _lat.get(url, seconds) + 0.3 * seconds


def _generate(model: str, messages: Sequence[dict], max_tokens: int, temperature: float = 0.0, seed: int = 0) -> str:
    last: Exception | None = None
    for attempt in range(MAX_RETRIES):
        u, t0 = None, time.time()
        try:
            if model in _clients and time.time() - _clients[model][1] > ENDPOINT_TTL:
                _clients.pop(model)                               # re-pick: replicas may have joined since
            if model not in _clients:
                from openai import OpenAI
                url = pick_url(model_urls(model))
                _clients[model] = (OpenAI(base_url=url, api_key="EMPTY", timeout=600.0, max_retries=0), time.time())
            u, t0 = str(_clients[model][0].base_url), time.time()
            r = _clients[model][0].chat.completions.create(
                model=model, messages=for_model(model, messages), max_tokens=int(max_tokens),
                temperature=float(temperature), seed=int(seed))
            _observe(u, time.time() - t0)
            _bump("generations")
            return r.choices[0].message.content or ""
        except Exception as e:                                    # noqa: BLE001
            last = e
            if u:
                _observe(u, time.time() - t0)                     # a timeout or error counts at its elapsed time
            _bump("retries")
            _clients.pop(model, None)                             # re-read endpoints on reconnect
            time.sleep(min(30.0, 1.5 * 2 ** attempt))
    _bump("errors")
    raise RuntimeError(f"generation failed for {model} after {MAX_RETRIES} attempts: {last}")


def memo_call(key: str, fn) -> str:
    """Memoise any deterministic str-valued call (e.g. a tool run) in the same shared memo as the generations."""
    with _LOCK:
        mem, shard = _memo()
    if key not in mem:
        v = fn()
        with _LOCK:
            mem[key] = v
            shard.execute("INSERT OR REPLACE INTO memo VALUES (?, ?)", (key, v))
            shard.commit()
    return mem[key]


def complete(model: str, messages: Sequence[dict], max_tokens: int = 512,
             cache_key: str | None = None) -> str:
    """One deterministic completion, disk-memoized. `cache_key` is an optional prefix on the content hash (part
    of the memo key, never a replacement for the hash) -- see `content_key`."""
    return complete_batch(model, [messages], [cache_key] if cache_key else None, max_tokens, 1)[0]


CONCURRENCY = count("RTE_CONCURRENCY", 64)   # in-flight requests per batch; raise it for a
                                                            # dedicated warm-up job that has the fleet to itself


def _fan(fn, items: list, concurrency: int | None) -> list:
    """fn over items on a thread pool (vLLM batches server-side); results in order."""
    with ThreadPoolExecutor(max_workers=max(1, min(concurrency or CONCURRENCY, len(items)))) as ex:
        return list(ex.map(fn, items))


def complete_batch(model: str, batch: Sequence[Sequence[dict]], keys: Sequence[str] | None = None,
                   max_tokens: int = 512, concurrency: int | None = None,
                   sampling: Sequence[tuple[float, int]] | None = None) -> list[str]:
    """Fan out over a thread pool — vLLM batches server-side. Results follow `batch` order.

    Deduplicates WITHIN the batch as well as against the memo: agents that share a prompt
    signature emit a byte-identical prompt, so a measurement sweep hands us the same request
    hundreds of times in one call, and without this they would all miss in parallel and regenerate
    the identical prompt once per agent. `keys` are optional prefixes on the hash of the full request (part
    of the memo key, never a replacement for the hash) -- see `content_key`. `sampling` (one (temperature, seed) per
    request; default greedy) samples instead, deduplicated within the batch but never memoised (why:
    midian.backends.llm, DE-CLONED POPULATIONS)."""
    batch = list(batch)
    if keys is not None and len(keys) != len(batch):
        raise ValueError(f"keys/batch length mismatch: {len(keys)} vs {len(batch)}")
    prefixes = list(keys) if keys is not None else [None] * len(batch)
    if sampling is not None:
        keys = [f"{content_key(model, m, max_tokens, p)}|t{t:g}s{sd}"
                for m, p, (t, sd) in zip(batch, prefixes, sampling)]
        first = {k: i for i, k in reversed(list(enumerate(keys)))}
        _bump("misses", len(first))
        texts = dict(zip(first, _fan(lambda i: _generate(model, batch[i], max_tokens, *sampling[i]),
                                     list(first.values()), concurrency)))
        return [texts[k] for k in keys]
    keys = [content_key(model, m, max_tokens, pre) for m, pre in zip(batch, prefixes)]
    with _LOCK:
        mem, shard = _memo()
        answer = {k: mem[k] for k in keys if k in mem}
        todo = {k: i for i, k in enumerate(keys) if k not in mem}
    if todo:
        with _LOCK:                               # another job may have generated these since we started
            _refresh()
            answer.update({k: mem[k] for k in todo if k in mem})
            todo = {k: i for k, i in todo.items() if k not in mem}
    _bump("hits", sum(1 for k in keys if k not in todo))
    _bump("misses", len(todo))                    # misses == unique generations, not positions
    if todo:
        rows = list(zip(todo, _fan(lambda i: _generate(model, batch[i], max_tokens), list(todo.values()), concurrency)))
        answer.update(rows)
        with _LOCK:
            mem.update(rows)
            shard.executemany("INSERT OR REPLACE INTO memo VALUES (?, ?)", rows)
            shard.commit()
    return [answer[k] for k in keys]


def stats() -> dict:
    with _LOCK:
        s = dict(_STATS)
    tot = s["hits"] + s["misses"]
    return s | {"cache_hit_rate": s["hits"] / tot if tot else 0.0}


def reset_stats() -> None:
    with _LOCK:
        _STATS.update(dict.fromkeys(_STATS, 0))


def compact() -> int:
    """Merge every shard into one file and delete the ones merged. Run BETWEEN stages: a shard
    still being written by a live process would lose whatever it writes after the merge.
    Shards are copied one at a time inside SQLite (ATTACH), so peak memory is a few MB however
    large the cache is; reading them all into a dict first needed more RAM than the login node has."""
    out = CACHE_DIR / "memo_compact.sqlite"
    old = [f for f in sorted(CACHE_DIR.glob("*.sqlite")) if f != out]
    con = _open(out)
    for i, f in enumerate(old, 1):
        con.execute("ATTACH DATABASE ? AS shard", (str(f),))
        con.execute("INSERT OR REPLACE INTO memo SELECT k, v FROM shard.memo")
        con.commit()
        con.execute("DETACH DATABASE shard")
        if i % 500 == 0:
            print(f"  merged {i}/{len(old)} shards", flush=True)
    rows = con.execute("SELECT count(*) FROM memo").fetchone()[0]
    con.close()
    for f in old:
        f.unlink()
    print(f"compacted {len(old)} shard(s) -> {out} ({rows} rows)")
    return rows


if __name__ == "__main__":                        # python -m midian.llm_client compact
    import sys
    if sys.argv[1:2] == ["compact"]:
        compact()
    else:
        print(json.dumps(endpoints(), indent=2))
