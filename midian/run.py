"""Grid runner (docs/experimental_design.md).
    python -m midian.run --grid smoke [--seeds 1-3] [--methods a,b] [--workers N] [--dry-run]

A cell = one point of the CELL axes; a unit = (cell, seed): one World, one paired task stream shared by every
method, the oracle line executed once. Each row is its own JSON file under results/<grid>/rows.d (atomic, resumable);
rows.csv is materialised at the end."""
import argparse
import glob
import hashlib
import json
import os
import pkgutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np
import yaml

import midian.methods
from midian.methods import keys
from midian.methods.keys import jkey

from .budget import Budget
from .config import RTE_DATA as _DATA
from .methods import load_method
from .world import World

RTE_DATA = str(_DATA)                        # str: expanded into backend_kwargs strings and paths
CELL = ("backend", "n", "K", "dist", "beta", "liar_select", "collude", "declared_source", "lie_mode", "demand",
        "b", "Q")
EXTRA = ("churn", "sabotage", "mission")      # optional block keys: in a row id only when a cell has them
log = lambda m: print(m, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ config files
CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "grids")


class UniqueKeyLoader(yaml.SafeLoader):
    """yaml.SafeLoader that rejects a mapping key given twice (PyYAML silently keeps the last one)."""


def _unique_mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def _read_yaml(path):
    with open(path) as fh:
        return yaml.load(fh, Loader=UniqueKeyLoader) or {}


def _expand_sets(x, sets):
    """Replace every `{set: NAME}` by sets[NAME] (itself expanded), anywhere in x. A set that is a list and sits inside
    a method list becomes a nested list, which method_specs flattens -- exactly what a YAML alias did before."""
    if isinstance(x, list):
        return [_expand_sets(v, sets) for v in x]
    if not isinstance(x, dict):
        return x
    if set(x) == {"set"}:
        if x["set"] not in sets:
            raise KeyError(f"unknown set {x['set']!r} (define it under _sets in 00_base.yaml)")
        return sets[x["set"]]
    return {k: _expand_sets(v, sets) for k, v in x.items()}


def load_config(path=None) -> dict:
    """The grid config as one dict {defaults, _sets, grids}, named sets expanded.

    `path` is a directory (default configs/grids/) or a single YAML file. A directory is read in sorted file order: the
    first file (00_base.yaml) holds `defaults` and `_sets`, every other file holds only `grids:`; a grid defined twice
    raises. Every file is read with a loader that rejects duplicate keys. Two references replace YAML aliases, which
    cannot cross files: `{set: NAME}` anywhere stands for _sets[NAME], and a grid's `use: NAME` merges the mapping
    _sets[NAME] under the grid's own keys (the grid wins, as with `<<:`)."""
    path = path or CONFIG
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.yaml")))
        cfg = _read_yaml(files[0])
        cfg["grids"] = dict(cfg.get("grids") or {})
        for f in files[1:]:
            doc = _read_yaml(f)
            if set(doc) - {"grids"}:
                raise ValueError(f"{f}: only `grids:` belongs here (defaults and _sets live in {files[0]})")
            for g, v in (doc.get("grids") or {}).items():
                if g in cfg["grids"]:
                    raise ValueError(f"grid {g!r} defined twice (again in {f})")
                cfg["grids"][g] = v
    else:
        cfg = _read_yaml(path)
    sets = {}
    for name, v in (cfg.get("_sets") or {}).items():       # a set may use sets defined above it
        sets[name] = _expand_sets(v, sets)
    grids = {}
    for g, v in cfg["grids"].items():
        if isinstance(v, dict) and "use" in v:
            v = {**sets[v["use"]], **{k: x for k, x in v.items() if k != "use"}}
        grids[g] = _expand_sets(v, sets)
    return {**cfg, "_sets": sets, "grids": grids}


# ------------------------------------------------------------------ config -> units
def seeds(spec):
    """'1-10' | '1,3,5' | 5 -> list[int]"""
    if isinstance(spec, int):
        return list(range(1, spec + 1))
    out = []
    for p in str(spec).split(","):
        lo, _, hi = p.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


# not methods, or rivals added after the `all` grids ran (listed explicitly)
NOT_IN_ALL = ("base", "keys", "verbal_confidence")


def all_methods(backend):
    """Every algorithmic method file (frameworks are listed explicitly in their own grids: one supervisor call per
    task); LLM-only classes only on the llm backend."""
    names = [m.name for m in pkgutil.iter_modules(midian.methods.__path__)
             if not m.ispkg and not m.name.startswith("_") and m.name not in NOT_IN_ALL]
    return [n for n in names if backend == "llm" or not getattr(load_method(n), "requires_llm", False)]


MIDIAN_ABLATIONS = [{"name": "midian", "params": p}
                    for p in ({"verify": False}, {"audit": False}, {"audit": False, "verify": False})]


def method_specs(block):
    ms = block["methods"]
    ms = (all_methods(block["backend"]) + MIDIAN_ABLATIONS + list(block.get("extra") or []) if ms == "all"
          else [x for m in ms for x in (m if isinstance(m, list) else [m])])
    ms = [{"name": m, "params": {}} if isinstance(m, str) else {"name": m["name"], "params": m.get("params") or {}}
          for m in ms]
    # one spec per arm ("all" + extra can repeat one)
    ms = list({m["name"] + jkey(m["params"]): m for m in ms}.values())
    # LLM-only methods are dropped off the llm backend too, so a bernoulli mirror of a framework grid skips them, not
    # fails them; `allow_llm_methods: true` opts a non-llm grid back in (the frameworks need a supervisor endpoint, not
    # an llm world)
    drop = set(block.get("exclude") or [])
    llm = block["backend"] == "llm" or bool(block.get("allow_llm_methods"))
    # oracle_bound is a runner line, not a Method (run.bound_line): llm outcomes only, dropped like the LLM-only methods
    return [m for m in ms
            if m["name"] not in drop and (llm or m["name"] != "oracle_bound"
                                          and not getattr(load_method(m["name"]), "requires_llm", False))]


def blocks(cfg, grid):
    """Grid -> list of axis blocks: defaults < mirror_of source < grid < each `blocks:` entry."""
    g = dict(cfg["grids"][grid])
    while "mirror_of" in g:
        g = {**cfg["grids"][g.pop("mirror_of")], **g}      # mirrors may chain (n100 -> n1000 -> ...)
    base = {**cfg["defaults"], **{k: v for k, v in g.items() if k != "blocks"}}
    out = []
    for b in g.get("blocks") or [{}]:
        blk = {**base, **b}
        blk.update({f: v if isinstance(v, list) else [v] for f, v in blk.items() if f in CELL and f != "backend"})
        out.append(blk)
    return out


def _typed(cell: dict) -> dict:
    """The CELL axes with the types row ids hash: n, K, b, Q int and beta float."""
    return {**cell, **{k: int(cell[k]) for k in ("n", "K", "b", "Q")}, "beta": float(cell["beta"])}


def cells(blk):
    axes = [blk[f] if f != "backend" else [blk["backend"]] for f in CELL]
    for combo in product(*axes):
        c = _typed(dict(zip(CELL, combo)))
        c["backend_kwargs"] = dict(blk.get("backend_kwargs") or {})   # as written: "$RTE_DATA/..." unexpanded (D1)
        c["churn"] = blk.get("churn")                                   # optional {frac, every}; absent -> None
        c["sabotage"] = blk.get("sabotage")                             # optional {from: t0} (World.sabotage)
        c["mission"] = blk.get("mission")                               # optional {k} (World.mission)
        cal = expand(c["backend_kwargs"]).get("calibrate_from")
        assert not cal or os.path.exists(cal), \
            f"calibrate_from={cal} missing: measure the live S first (bernoulli_scale must be calibrated)"
        yield c


def expand(backend_kwargs) -> dict:
    """backend_kwargs as the backend reads them: $RTE_DATA and other environment variables expanded in string values.

    Only the World sees the expanded form. Row ids hash, and rows store, the strings as the config writes them
    (decision D1), so neither depends on where RTE_DATA points."""
    return {k: os.path.expandvars(v.replace("$RTE_DATA", RTE_DATA)) if isinstance(v, str) else v
            for k, v in backend_kwargs.items()}


def row_id(cell, method, params, seed):
    # only churn / sabotage / mission cells carry these: every other id is unchanged
    tail = "".join(f"|{k}={jkey(cell[k])}" for k in EXTRA if cell.get(k))
    key = f"{jkey({f: cell[f] for f in CELL})}|{jkey(cell['backend_kwargs'])}|{method}|{jkey(params)}|{seed}{tail}"
    return hashlib.blake2b(key.encode(), digest_size=16).hexdigest()


def cell_of_row(r) -> dict:
    """The runner's cell rebuilt from a stored row (CSV or rows.d): CELL typed as row ids hash it, backend_kwargs,
    churn, sabotage and mission (None when the row has none)."""
    cell = _typed({f: r[f] for f in CELL})
    for k in list(cell):
        if hasattr(cell[k], "item"):
            cell[k] = cell[k].item()         # numpy scalars -> python, so jkey matches
    bk = r.get("backend_kwargs", "{}")
    cell["backend_kwargs"] = json.loads(bk) if isinstance(bk, str) and bk.startswith("{") else (bk or {})
    for k in EXTRA:
        v = r.get(k, "")
        cell[k] = json.loads(v) if isinstance(v, str) and v.startswith("{") else None
    return cell


def rid_of_row(r) -> str:
    """row_id recomputed from a stored row (CSV or rows.d): lets a CSV written without `rid` be re-keyed.

    It hashes the backend_kwargs the row stores. Rows written before D1 store the $RTE_DATA-expanded path and keep
    their old id here; scripts/checks/migrate_rte_data_ids.py rewrites them to the unexpanded string and the new id."""
    cell = cell_of_row(r)
    p = r.get("params", "{}")
    params = json.loads(p) if isinstance(p, str) else (p or {})
    return row_id(cell, r["method"], params, int(r["seed"]))


# ------------------------------------------------------------------ one unit
COMM = ("probes", "reports", "messages", "tasks")      # total communication = these four (docs/architecture.md)


def by_family(outcomes, stream, K):
    """Mean outcome per task family over the stream (None for a family no task drew): rare-family behaviour under
    skewed demand."""
    o, f = np.asarray(outcomes, float), np.array([t.family for t in stream])
    return [round(float(o[f == k].mean()), 4) if (f == k).any() else None for k in range(K)]


def metrics(outcomes, liar, build, run, Q, wall_build, wall_route, wall_total):
    late = min(500, max(1, Q // 4))
    s = float(np.mean(outcomes))
    blocks = np.asarray(outcomes, float)[:Q // 100 * 100].reshape(-1, 100).mean(1) if Q >= 100 else np.array([s])
    return {"success": s, "success_late": float(np.mean(outcomes[-late:])), "n_late": late,
            "success_by_block": [round(float(x), 4) for x in blocks],        # per 100 tasks (learning / churn curves)
            "misroute_to_liar": float(np.mean(liar)),
            **{f"build_{k}": v for k, v in build.items() if k != "tasks"},
            "build_total_comm": sum(build[k] for k in COMM),
            **{f"{k}_per_task": v / Q for k, v in run.items()},
            "total_comm_per_task": sum(run[k] for k in COMM) / Q,
            "wall_clock_build": wall_build, "wall_clock_per_task": wall_route / Q,
            "wall_clock_per_task_total": wall_total / Q,
            # every task's outcome in stream order ("b:" keeps pandas from reading it as a number): missions, recovery
            "outcomes": "b:" + "".join("1" if o else "0" for o in outcomes)}


def execute(world, task, ret):
    """int -> execute it. list -> route-to-many: execute all, majority of outcomes (ties -> 0); docs/architecture.md."""
    agents = [int(a) for a in np.atleast_1d(ret)]
    outs = [world.execute(a, task) for a in agents]
    return (outs[0] if len(outs) == 1 else int(2 * sum(outs) > len(outs))), agents, outs


def churn_due(churn, i):
    return bool(churn) and i > 0 and i % int(churn["every"]) == 0


def wave_ends(wave, i):
    """Team waves (block key mission: {k, wave}, decision 143): `wave` = k * missions in flight tasks; an agent fills
    one role per wave and is free again when the wave ends."""
    return bool(wave) and i > 0 and i % wave == 0


def oracle_line(world, stream, churn, wave=None):
    """The oracle re-picks by true S after every churn event and always knows the arrivals; in team waves it takes the
    best free agent (greedy, in stream order: not the best assignment of a whole wave)."""
    outs, liar, busy = [], [], np.zeros(world.n, bool) if wave else None
    for i, t in enumerate(stream):
        if churn_due(churn, i):
            world.churn(churn["frac"])
            world.seen_epoch[:] = world.epoch
        if wave_ends(wave, i):
            busy[:] = False
        a = world.oracle(t, busy)
        if wave:
            busy[a] = True
        outs.append(world.execute(a, t))
        liar.append(world.liars[a])
    return outs, liar


def batches(a):
    """a[:4], the next 8, 16, ... up to 1,024 at a time: few calls when the first agents decide, wide ones (one store
    write each, so a failed call loses little) when they do not."""
    i, k = 0, 4
    while i < a.size:
        yield a[i:i + k]
        i, k = i + k, min(2 * k, 1024)


def bound_line(world, stream, scope):
    """Strict upper bounds on this stream (decision 116), read like the oracle line: charged nothing, the same in every
    liar regime (outcomes ignore lies). scope "task": a task counts as solved if ANY agent solves it, so no router beats
    it here. "family": the best single agent per family over that family's tasks here, so no router that keeps one
    agent per family for the whole stream (the oracle, declared argmax, halving) beats it; routers that switch agents
    within a family as they learn (MIDIAN online, the bandits) are bounded by "task" only. Exact: agents are asked in
    order of measured S, one per behaviour (LLMBackend.behaviour); "task" stops at a task's first solver, "family"
    drops an agent once its remaining tasks could not lift it past the best so far. Returns (outcomes, liar flags,
    outcomes asked)."""
    if scope not in ("task", "family"):
        raise ValueError(f"oracle_bound: unknown scope {scope!r}")
    # ponytail: llm only. bernoulli's execute_many draws test-task outcomes unlike execute; give it one that matches.
    if world.backend_name != "llm":
        raise NotImplementedError("oracle_bound runs on the llm backend only")
    fam, inst = np.array([t.family for t in stream]), np.array([t.instance for t in stream])
    pick, asked = np.empty(len(stream), np.int64), 0
    for f in np.unique(fam):
        idx, reps = np.flatnonzero(fam == f), {}
        for a in np.argsort(-world.S[:, f], kind="stable"):
            reps.setdefault(world.backend.behaviour(int(a), int(f)), int(a))
        reps = np.fromiter(reps.values(), np.int64)
        pick[idx], best = reps[0], -1
        for ags in batches(reps):
            if scope == "task":
                o = world.backend.execute_many(ags[:, None], f, inst[idx][None, :])
                asked += o.size
                ok = o.any(0)
                pick[idx[ok]] = ags[o[:, ok].argmax(0)]
                idx = idx[~ok]
                if not idx.size:
                    break
                continue
            cor, alive = np.zeros(ags.size, np.int64), np.ones(ags.size, bool)
            for j in range(0, idx.size, 4):                     # 4 tasks per call, then prune
                alive &= cor + idx.size - j > best              # could still beat the best agent so far
                if not alive.any():
                    break
                o = world.backend.execute_many(ags[alive][:, None], f, inst[idx[j:j + 4]][None, :])
                asked += o.size
                cor[alive] += o.sum(1)
            if alive.any() and cor[alive].max() > best:         # alive to the end: asked on every task
                i = np.flatnonzero(alive)[cor[alive].argmax()]
                best, pick[idx] = cor[i], ags[i]
    outs = [world.execute(int(a), t) for a, t in zip(pick, stream)]
    return outs, [world.liars[a] for a in pick], asked


def run_method(world, stream, spec, b, churn=None, wave=None):
    m = load_method(spec["name"])(**spec["params"])
    view = world.view(m.needs)
    if wave:
        view.busy = np.zeros(world.n, bool)                # set before build: halving then keeps its full ranking
    world.reset()
    budget = Budget(b)
    t0 = time.perf_counter()
    m.build(view, budget)
    wall_build = time.perf_counter() - t0
    build = world.ledger.snapshot()
    world.ledger.reset()
    if build["probes"] > budget.total_probes(world.n, world.K):
        log(f"  [WARNING] {spec['name']}: build spent {build['probes']} probes"
            f" > budget {budget.total_probes(world.n, world.K)}")
    outcomes, liar, route, t_run, repair, events = [], [], 0.0, time.perf_counter(), dict.fromkeys(build, 0), 0
    if not churn and hasattr(m, "prefetch"):  # concurrent framework requests (FrameworkMethod.prefetch)
        t = time.perf_counter()
        m.prefetch(stream)
        route += time.perf_counter() - t
    for i, task in enumerate(stream):
        if churn_due(churn, i):                                        # replace agents, let the method repair; cost is
            ids = world.churn(churn["frac"])
            before = world.ledger.snapshot()
            m.churn(ids, ids)
            events += 1
            for k, v in world.ledger.diff(before).items():
                repair[k] += v   # charged like any other run-time spend
        if wave_ends(wave, i):
            freed = np.flatnonzero(view.busy)
            view.busy[:] = False
            m.busy(freed)
        t = time.perf_counter()
        ret = m.fetch(task)
        route += time.perf_counter() - t
        if wave and view.busy[np.atleast_1d(ret)].any():
            raise RuntimeError(f"{spec['name']} picked an agent already on this wave's team (no team-wave support)")
        o, agents, outs = execute(world, task, ret)
        t = time.perf_counter()
        for a, oa in zip(agents, outs):
            m.observe(task, a, oa)
        route += time.perf_counter() - t
        if wave:
            view.busy[agents] = True
            m.busy(agents)
        outcomes.append(o)
        liar.append(world.liars[agents[0]])
    return {**metrics(outcomes, liar, build, world.ledger.snapshot(), len(stream), wall_build, route,
                      time.perf_counter() - t_run),
            "success_by_family": by_family(outcomes, stream, world.K),
            **({"excluded_honest": int((ex & ~world.liars).sum()), "excluded_liars": int((ex & world.liars).sum())}
               if (ex := getattr(m, "excluded", None)) is not None else {}),   # audited arms: reporters excluded
            **({f"repair_{k}_per_event": v / events for k, v in repair.items() if k != "tasks"} if events else {}),
            "method_stats": jkey(getattr(m, "stats", {}))}  # e.g. framework picks/fallbacks, LLM-descent parse failures


def run_unit(cell, seed, specs, rows_dir, grid):
    sab, mis = cell.get("sabotage"), cell.get("mission")
    world = World(**{k: cell[k] for k in CELL if k not in ("b", "Q")}, seed=seed,
                  backend_kwargs=expand(cell["backend_kwargs"]) or None, sabotage=sab["from"] if sab else None,
                  mission=mis["k"] if mis else None)
    wave = mis["k"] * mis["wave"] if mis and "wave" in mis else None
    stream = world.tasks(cell["Q"])
    st = world.stats()
    base = {**{f: cell[f] for f in CELL}, "backend_kwargs": jkey(cell["backend_kwargs"]), "seed": seed, "grid": grid,
            "n_agents": world.n, "n_liars": st.pop("n_liars"),
            **{("" if k.startswith("skill_") else "skill_") + k: v
               for k, v in st.items() if k not in ("n", "K", "dist", "beta", "backend")}}
    base["churn"] = jkey(cell["churn"]) if cell.get("churn") else ""
    base["sabotage"] = jkey(sab) if sab else ""
    base["mission"] = jkey(mis) if mis else ""
    oracle, liar = oracle_line(world, stream, cell.get("churn"), wave)
    zero = dict.fromkeys(world.ledger.snapshot(), 0)

    def line(outs, liar):                                  # a reference line's row: no cost, every task executed
        return {**metrics(outs, liar, zero, {**zero, "tasks": len(stream)}, len(stream), 0, 0, 0),
                "success_by_family": by_family(outs, stream, world.K)}

    rows = {"oracle": {"method": "oracle", "params": "{}", **line(oracle, liar)}}
    failed = []
    for s in specs:
        try:
            if s["name"] == "oracle_bound":                  # a reference line, not a Method: it reads true outcomes
                if cell.get("churn") or sab:
                    raise ValueError("oracle_bound: no bound under churn or sabotage (outcomes change mid-stream)")
                outs, lf, asked = bound_line(world, stream, s["params"].get("scope"))
                r = {**line(outs, lf), "method_stats": jkey({"asked": asked})}
            else:
                r = run_method(world, stream, s, cell["b"], cell.get("churn"), wave)
            rows[s["name"] + jkey(s["params"])] = {"method": s["name"], "params": jkey(s["params"]), **r}
        except Exception as e:                       # one bad method must not kill the unit
            failed.append(f"{s['name']}: {type(e).__name__}: {e}")
            log(traceback.format_exc())
    for k, r in rows.items():
        rid = row_id(cell, r["method"], json.loads(r["params"]), seed)
        r = {**base, **r, "oracle_success": rows["oracle"]["success"]}
        r["regret"] = r["oracle_success"] - r["success"]
        tmp = f"{rows_dir}/{rid}.json.tmp{os.getpid()}"
        with open(tmp, "w") as fh:
            json.dump(r, fh, default=str)
        os.replace(tmp, f"{rows_dir}/{rid}.json")
    return failed


def consolidate(out, prune: bool = False, force: bool = False):
    """Merge rows.d INTO rows.csv (additive, deduplicated on `rid`) and optionally delete the files merged.

    Additive because a sweep can write millions of one-row files: pruning keeps rows.d small so this stays cheap and
    the resume set stays fast to build. `rid` is the rows.d filename, carried into the CSV so resume can read it back.
    Safe under concurrency: the CSV is written atomically and re-read each call, so the worst a race costs is a
    duplicate row, which the dedup removes. Files are unlinked only AFTER the CSV that contains them is in place."""
    import pandas as pd
    csv = f"{out}/rows.csv"
    # A grid whose results dir holds `.merge_owner` has ONE dedicated merger; everyone else must keep its hands off
    # rows.csv. Read-then-write is not atomic, so concurrent consolidates overwrite each other with stale snapshots --
    # and with prune that deletes a row's file after a competing write has already dropped it from the CSV.
    if not force and os.path.exists(f"{out}/.merge_owner"):
        return 0
    names = sorted(f for f in os.listdir(f"{out}/rows.d") if f.endswith(".json"))   # snapshot: later arrivals wait
    frames = []
    if os.path.exists(csv):
        # round_trip: pandas' default float parser is not exact (0.08399999999999996 -> 0.0839999999999999), which let a
        # row living only in the CSV drift a few ulps on every merge (docs/errata.md, erratum 31)
        old = pd.read_csv(csv, low_memory=False, float_precision="round_trip")
        if "rid" not in old.columns or old.rid.isna().any():     # a CSV rebuilt by pre-guard code has no rid: re-key it
            old["rid"] = [rid_of_row(r) for _, r in old.iterrows()]   # so dedup works and nothing doubles
        frames.append(old)
    if names:
        def _read(f):                            # a concurrent merger may unlink between the listing and the read
            try:
                with open(f"{out}/rows.d/{f}") as fh:
                    return {**json.load(fh), "rid": f[:-5]}
            except (FileNotFoundError, json.JSONDecodeError):
                return None  # gone, or caught mid-write: it is in the CSV already or will be next pass
        with ThreadPoolExecutor(max_workers=32) as ex:  # NFS small-file reads are latency-bound: fan out
            got = [r for r in ex.map(_read, names, chunksize=256) if r is not None]
        names = [r["rid"] + ".json" for r in got]        # prune only what was actually read
        if got:
            frames.append(pd.DataFrame(got))
    if not frames:
        return 0
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="rid", keep="last")
    lead = [c for c in (*CELL, "method", "params", "seed") if c in df.columns]
    tmp = f"{csv}.tmp{os.getpid()}"
    df[lead + [c for c in df.columns if c not in lead]].sort_values(lead).to_csv(tmp, index=False)
    os.replace(tmp, csv)
    if prune:
        done = set(df.rid.dropna())
        def _rm(f):
            try:
                os.unlink(f"{out}/rows.d/{f}")
            except FileNotFoundError:
                pass
        with ThreadPoolExecutor(max_workers=32) as ex:  # NFS unlinks are latency-bound too: ~80/s serial
            list(ex.map(_rm, [f for f in names if f[:-5] in done], chunksize=256))
    return len(df)


def _star(args):
    return run_unit(*args)


def main(argv=None):
    p = argparse.ArgumentParser("midian.run")
    p.add_argument("--config", default=CONFIG, help="configs/grids/ (default) or one YAML file")
    p.add_argument("--grid", required=True)
    p.add_argument("--seeds")
    p.add_argument("--methods")
    p.add_argument("--workers", type=int)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only", help="cell filter, e.g. beta=0.25,collude=true (splits one grid over many jobs)")
    p.add_argument("--params", help='one param variant of --methods, as JSON, e.g. {"peer_reported": true}')
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    pick = set(seeds(a.seeds)) if a.seeds else None      # --seeds selects within each block's plan (decision 127)
    if pick and (stray := pick - {s for blk in blocks(cfg, a.grid) for s in seeds(blk["seeds"])}):
        sys.exit(f"[midian.run] --seeds {sorted(stray)} not planned by any block of {a.grid}")
    out = f"{RTE_DATA}/results/{a.grid}"
    rows_dir = f"{out}/rows.d"
    have = {f[:-5] for f in os.listdir(rows_dir)} if os.path.isdir(rows_dir) else set()
    if os.path.exists(f"{out}/rows.csv"):        # rows merged into the CSV and pruned from rows.d are still DONE
        try:
            import pandas as pd
            have |= set(pd.read_csv(f"{out}/rows.csv", usecols=["rid"]).rid.dropna())
        except (ValueError, KeyError):
            pass      # pre-rid CSV: its rows.d files are still on disk, so `have` is right
    units = []
    for blk in blocks(cfg, a.grid):
        specs = [s for s in method_specs(blk) if not a.methods or s["name"] in a.methods.split(",")]
        if a.params is not None:                                       # one variant per job (long units, 2026-10-14)
            specs = [s for s in specs if s["params"] == json.loads(a.params)]
        only = dict(kv.split("=", 1) for kv in a.only.split(",")) if a.only else {}     # lie_mode=inflate:q=0.05
        for cell in cells(blk):
            if any(cell[k] != yaml.safe_load(v) for k, v in only.items()):     # yaml-typed: beta=0 == 0.0, collude=true
                continue
            for seed in (s for s in seeds(blk["seeds"]) if pick is None or s in pick):
                todo = [s for s in specs if row_id(cell, s["name"], s["params"], seed) not in have]
                if todo:
                    units.append((cell, seed, todo, rows_dir, a.grid))
    llm = any(u[0]["backend"] == "llm" for u in units)
    workers = 1 if llm else (a.workers or min(8, os.cpu_count()))
    log(f"[midian.run] grid={a.grid} units_todo={len(units)} rows_done={len(have)} workers={workers} out={out}")
    if a.dry_run:
        for c, seed, todo, *_ in units[:50]:
            log(f"  {' '.join(f'{f}={c[f]}' for f in CELL)} seed={seed} methods={[s['name'] for s in todo]}")
        return
    if not os.path.isdir(out):                   # a new directory holds current keys only: mark it (keys.SENTINEL)
        os.makedirs(out, exist_ok=True)          # exist_ok: units of a new grid may start at the same moment
        with open(f"{out}/{keys.SENTINEL}", "w") as fh:
            fh.write('{"created": "new"}')
    os.makedirs(rows_dir, exist_ok=True)
    t0 = time.perf_counter()
    fails = []
    if workers > 1:
        with get_context("fork").Pool(workers) as pool:
            for i, f in enumerate(pool.imap_unordered(_star, units), 1):
                fails += f
                log(f"[{i}/{len(units)}] +1 unit  {time.perf_counter()-t0:.0f}s")
    else:
        for i, u in enumerate(units, 1):
            fails += run_unit(*u)
            log(f"[{i}/{len(units)}] {u[0]['dist']} n={u[0]['n']} beta={u[0]['beta']} seed={u[1]}"
                f"  {time.perf_counter()-t0:.0f}s")
    log(f"[midian.run] {consolidate(out)} rows -> {out}/rows.csv in {time.perf_counter()-t0:.0f}s"
        + (f"; FAILED: {sorted(set(fails))}" if fails else ""))
    if fails:   # an arm wrote no row (e.g. the D1 guard refused it): exit 3, so a LOCAL launcher re-run retries it
        sys.exit(3)


if __name__ == "__main__":
    main()
