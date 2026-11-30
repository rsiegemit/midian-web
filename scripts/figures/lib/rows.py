"""Reading stored result rows, and the per-row helpers every figure / number script shares.

    read_rows(grid)        rows.d/*.json + rows.csv of one grid under the current method keys (midian.methods.keys)
    load_fw(grid)          read_rows, one row per rid and per full cell key (every row, b and channel included)
    label(method, params)  the arm's label, as midian.analyze builds it
    cell_key(df, cols)     one key per row: the midian.run.CELL columns + backend_kwargs + `cols`
    self_described(df)     the live headline's channel: self-described declarations (rows without a channel kept)
    swap_fixed(df)         the 10-seed build's MIDIAN: fixed-MIDIAN rows in place of midian{} where they exist
    pooled(load, grids)    load(g) for every grid and its seed / MIDIAN-fix mirrors (grids.with_s4_10), swap_fixed
    any_agent_bound(oracle, cell)  the *_new builds' any-agent bound line over an oracle line's rows (decision 120)
    stat(df, key)          one number per row from the method_stats JSON column
    pending_reruns()       {(grid, framework, dist, regime)} whose erratum-28 rerun is outstanding
RESULTS is $RTE_DATA/results (midian.config).
"""

from __future__ import annotations

import glob
import json
import os
from functools import cache

import numpy as np
import pandas as pd

from midian.analyze import ALIAS
from midian.config import RTE_DATA
from midian.methods import keys
from scripts.figures.lib import grids
from scripts.figures.lib.regimes import tag

RESULTS = f"{RTE_DATA}/results"


def read_rows(grid, usecols=None, where=None, rowsd=True, csv_first=False):
    """Every stored row of `grid`, method keys normalised; rows.d first (a rerun writes rows.d only), then rows.csv.
    usecols: rows.csv columns to read (those present); where(frame) -> frame filters rows.csv chunk by chunk after
    normalising (rows.d is small and read whole); rowsd=False skips rows.d; csv_first puts rows.csv first.
    No de-duplication: callers drop duplicate rids as they need. Nothing stored -> an empty frame."""
    d = f"{RESULTS}/{grid}"
    fr = (
        [
            keys.normalize(
                pd.DataFrame(
                    [
                        {**json.load(open(f)), "rid": os.path.basename(f)[:-5]}  # the file name IS the rid
                        for f in glob.glob(f"{d}/rows.d/*.json")
                    ]
                ),
                d,
            )
        ]
        if rowsd
        else []
    )
    if os.path.exists(f"{d}/rows.csv"):
        cols = None if usecols is None else [c for c in usecols if c in pd.read_csv(f"{d}/rows.csv", nrows=0).columns]
        if where is None:
            fr.append(keys.normalize(pd.read_csv(f"{d}/rows.csv", usecols=cols, low_memory=False), d))
        else:
            fr.append(
                pd.concat(
                    where(keys.normalize(c, d))
                    for c in pd.read_csv(f"{d}/rows.csv", usecols=cols, chunksize=500000, low_memory=False)
                )
            )
    fr = [f for f in (fr[::-1] if csv_first else fr) if not f.empty]
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def load_fw(grid):
    """rows.d + rows.csv, one row per rid and per (full cell, seed, method, params) (cell_key); params as strings."""
    df = read_rows(grid)
    if df.empty:
        return df
    if "rid" in df:
        df = df.drop_duplicates("rid")
    df["params"] = df.params.astype(str)
    return df[~cell_key(df, ("seed", "method", "params")).duplicated()]


def label(method, params):
    p = json.loads(params) if isinstance(params, str) and params.startswith("{") else {}
    short = ",".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in sorted(p.items()))
    lab = method if not p else f"{method}[{short}]"
    return ALIAS.get(lab, lab)


def cell_key(df, cols=("seed",)):
    """One key per row: the midian.run.CELL columns present, backend_kwargs (one spelling for a rows.d dict and its
    rows.csv JSON) and `cols`, as strings (NaN -> "nan")."""
    from midian.run import CELL

    k = df[[c for c in (*CELL, "backend_kwargs", *cols) if c in df]].fillna("nan")
    if "backend_kwargs" in k:
        k["backend_kwargs"] = [
            json.dumps(json.loads(v) if isinstance(v, str) and v.startswith("{") else v, sort_keys=True, default=str)
            for v in k.backend_kwargs
        ]
    return pd.MultiIndex.from_frame(k.astype(str))


def self_described(df):
    """The live headline's channel (bar_figs, seed_tables): self-described declarations; rows that name no channel
    are kept."""
    return df[df.declared_source.isna() | (df.declared_source == "self_described")] if "declared_source" in df else df


FIXED = {"reagg": "keep"}  # the fixed MIDIAN (commit 1663638): the grids.fixes() mirrors run it on beta > 0 cells


def swap_fixed(df):
    """The 10-seed build's MIDIAN: wherever a (cell, seed) has a fixed-MIDIAN row (midian{reagg: keep}), that cell's
    plain midian{} rows are dropped and the fixed rows relabelled as plain MIDIAN (params "{}", label "midian").
    Cell = cell_key (the midian.run.CELL columns present + backend_kwargs). Every other row is untouched; a frame
    without fixed rows comes back as it is."""
    if df.empty or "method" not in df:
        return df
    p = [v if isinstance(v, dict) else json.loads(v) if isinstance(v, str) and v.startswith("{") else {}
         for v in df.get("params", pd.Series("{}", index=df.index))]
    mid = (df.method == "midian").to_numpy()
    fixed = mid & np.array([q == FIXED for q in p], dtype=bool)
    if not fixed.any():
        return df
    plain = mid & np.array([q == {} for q in p], dtype=bool)
    k = cell_key(df)
    keep = ~(plain & k.isin(k[fixed]))
    out, relabel = df[keep].copy(), fixed[keep]
    out.loc[relabel, "params"] = "{}"
    if "label" in out:
        out.loc[relabel, "label"] = label("midian", "{}")
    return out


def pooled(load, gs, rid=False):
    """swap_fixed of load(g) concatenated over every grid of grids.with_s4_10(gs) (the sources, plus their seed and
    MIDIAN-fix mirrors under RTE_SEEDS_4_10=1); `rid`: duplicate row ids dropped before the swap."""
    df = pd.concat([load(g) for g in grids.with_s4_10(gs)], ignore_index=True)
    return swap_fixed(df.drop_duplicates("rid") if rid else df)


def _bound_key(df):
    """(n, dist, Q, declone, seed) of each row: what an any-agent bound row is matched on (no declone key: 0)."""
    bk = [v if isinstance(v, dict) else json.loads(v) if isinstance(v, str) and v.startswith("{") else {}
          for v in df.get("backend_kwargs", pd.Series(None, index=df.index, dtype=object))]
    return pd.MultiIndex.from_arrays([df.n.astype(int), df.dist.astype(str), df.Q.astype(int),
                                      [int(b.get("declone", 0)) for b in bk], df.seed.astype(int)])


@cache
def _bounds():
    """(n, dist, Q, declone, seed) -> oracle_bound{scope: task} (params as stored) of every oracle_bound_* grid, via
    read_rows (never analysis.load, which rewrites rows.csv); a rid in rows.d and rows.csv counts once (rows.d's).
    Empty while no grid holds a row: the empty frame keeps the columns the filter needs."""
    empty = pd.DataFrame(columns=["rid", "method", "params", "n", "dist", "Q", "seed", "success"])
    fr = [read_rows(os.path.basename(d)) for d in glob.glob(f"{RESULTS}/oracle_bound_*")]
    df = pd.concat([empty, *fr], ignore_index=True).drop_duplicates("rid")
    df = df[(df.method == "oracle_bound") & (df.params.astype(str) == '{"scope":"task"}')]
    return pd.Series(df.success.to_numpy(float), index=_bound_key(df)).groupby(level=[0, 1, 2, 3, 4]).mean()


def any_agent_bound(oracle, cell):
    """The any-agent bound line beside an oracle line (*_new builds, post hoc, decision 120): oracle_bound{scope:
    task}, where a task counts if any agent solves it, so no router beats it on that stream. Taken for exactly the
    rows `oracle` the line averages, each matched on (n, dist, Q, declone, seed) -- bound rows are beta 0 (lies do not
    move outcomes), so a cartel line reuses them -- and averaged as the line is: per seed, then over seeds. None, after
    one warning naming `cell` and the seeds, where any of those rows has no bound row."""
    k = _bound_key(oracle)
    v, seed = _bounds().reindex(k).to_numpy(), k.get_level_values(-1)
    if np.isnan(v).any():
        print(f"[bound] {cell}: no any-agent bound row for seeds {sorted(set(seed[np.isnan(v)].tolist()))}: "
              "line not drawn")
        return None
    return float(pd.Series(v, index=seed).groupby(level=0).mean().mean())


def stat(df, key):
    """One number per row from the method_stats JSON column (NaN when absent)."""
    return df.get("method_stats", pd.Series(index=df.index, dtype=object)).map(
        lambda s: (json.loads(s) if isinstance(s, str) and s.startswith("{") else {}).get(key, np.nan)
    )


def pending_reruns():
    """{(grid, framework, dist, regime)} whose erratum-28 rerun is still outstanding -- those numbers carry an asterisk.
    Empty once finalize_stage2 has fired; the ablation grids stay pending between stage 1 and stage 2."""
    p = f"{RESULTS}/quarantine_units.tsv"
    if not os.path.exists(p) or os.path.exists(f"{RTE_DATA}/logs/DONE_stage2"):
        return set()
    u = pd.read_csv(p, sep="\t")
    if os.path.exists(f"{RTE_DATA}/logs/DONE_stage1"):
        u = u[u.grid.str.fullmatch(r"fw_live_n(1000|100)(_lowskill)?_sota")]
    u = u[
        [not landed(*k) for k in zip(u.grid, u.method, u.dist, u.beta, u.liar_select, u.seed)]
    ]  # a rerun on disk is not outstanding
    return {(g, m, d, tag(b, l)) for g, m, d, b, l in zip(u.grid, u.method, u.dist, u.beta, u.liar_select)}


def landed(grid, method, dist, beta, ls, seed, _c={}):
    """True when every param variant of `method` in `grid` has a row for (dist, beta, liar_select, seed)."""
    if grid not in _c:
        from midian.run import blocks, method_specs

        cfg = grids.config()
        want = {}
        for blk in blocks(cfg, grid) if grid in cfg["grids"] else []:
            for sp in method_specs(blk):
                want.setdefault(sp["name"], set()).add(json.dumps(sp["params"], sort_keys=True, separators=(",", ":")))
        df = load_fw(grid)
        have = (
            df.groupby(["method", "dist", "beta", "liar_select", "seed"]).params.nunique().to_dict()
            if not df.empty
            else {}
        )
        _c[grid] = (want, have)
    want, have = _c[grid]
    return have.get((method, dist, float(beta), ls, int(seed)), 0) >= len(want.get(method, {None}))
