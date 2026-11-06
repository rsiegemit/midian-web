"""Scored outcomes of a de-cloned live population (LLMBackend declone), kept beside the population instead of its
sampled texts (why: midian.backends.llm, DE-CLONED POPULATIONS).

Per population: `<population dir>/outcomes/*.sqlite`, every file read at first use. New outcomes go to ONE shared file,
`outcomes/shared.sqlite`, with SQLite locking: INSERT OR IGNORE, then read back, so the first writer of a key wins and
every process uses that same outcome (exact pairing across processes, exact replays; 2026-11-05, decision 30). Locking
needs a local disk: on the FAS cluster's NFS it hung, which is why the older per-process shards
(`<host>_<pid>.sqlite`, `nolock`, still read) let two processes that missed the same key keep different draws (vLLM
sampling is not batch-invariant): 0.07% of the FAS outcomes, rows reproduce to about +/-0.01 (docs/reproducing.md,
Tier 4). The build (scripts/data/build_declone.py) fills the store; a method that probes past the build adds to it."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SHARED = "shared.sqlite"


def _open(path: Path, readonly: bool = False) -> sqlite3.Connection:
    """Old shards are read without locks (each had one writer); shared.sqlite is opened read-write, with locking."""
    con = sqlite3.connect(f"file:{path}?" + ("nolock=1&mode=ro" if readonly else "mode=rwc"), uri=True,
                          check_same_thread=False, timeout=60.0)
    if not readonly:
        con.execute("PRAGMA journal_mode=TRUNCATE")
        con.execute("CREATE TABLE IF NOT EXISTS o (a INTEGER, f INTEGER, i INTEGER, v INTEGER, PRIMARY KEY (a, f, i))")
        con.commit()
    return con


class OutcomeStore:
    def __init__(self, directory: Path):
        self.dir, self._mem, self._shared = Path(directory) / "outcomes", None, None

    def _load(self) -> dict:
        if self._mem is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._mem = {}
            for f in sorted(self.dir.glob("*.sqlite")):
                if f.name == SHARED:
                    continue
                try:
                    con = _open(f, readonly=True)
                    self._mem.update(((a, fa, i), v) for a, fa, i, v in con.execute("SELECT a, f, i, v FROM o"))
                    con.close()
                except sqlite3.Error:
                    continue                                    # mid-write: its rows come next process
            # shared last, read-write: its first-writer values win over any old shard, and a read-write open rolls
            # back a hot journal left by a killed writer instead of failing (a read-only open would skip the file)
            self._shared = _open(self.dir / SHARED)
            self._mem.update(((a, fa, i), v) for a, fa, i, v in self._shared.execute("SELECT a, f, i, v FROM o"))
        return self._mem

    def get(self, keys) -> list:
        """Outcome per (agent, family, instance) key, None where not stored."""
        mem = self._load()
        return [mem.get(k) for k in keys]

    def put(self, rows) -> None:
        """rows: ((agent, family, instance), outcome). The first writer of a key wins; this process keeps the winner."""
        mem, rows = self._load(), [(int(a), int(f), int(i), int(v)) for (a, f, i), v in rows]
        con = self._shared
        con.executemany("INSERT OR IGNORE INTO o VALUES (?, ?, ?, ?)", rows)
        con.commit()
        q = "SELECT v FROM o WHERE a = ? AND f = ? AND i = ?"
        mem.update(((a, f, i), con.execute(q, (a, f, i)).fetchone()[0]) for a, f, i, _ in rows)
