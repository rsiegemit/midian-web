"""Pre-registered TF-IDF shortlist vs the deduplicated one (erratum 25): same cells, seeds, frameworks, paired by row.
    python scripts/analysis/diagnostics/dedup_compare.py            # every _dd grid against its source
Reads the _dd grid's rows.d + rows.csv (deduped by rid) and the source grid's rows.csv; pairs on
(cell, method, params minus dedup, seed); prints per (grid, dist, regime) means, the paired delta with a 95% seed
bootstrap, and how many cells had every framework byte-identical (the clone signature) before and after."""

from __future__ import annotations

import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from midian.config import RTE_DATA  # noqa: E402
from scripts.figures.lib.grids import SHORTLIST_SOURCES  # noqa: E402
from scripts.figures.lib.stats import bootstrap_ci  # noqa: E402

R = f"{RTE_DATA}/results"
_SL = {key: (honest, cartel) for _, key, honest, cartel in SHORTLIST_SOURCES}
SRC = {  # dedup and embed grids pair with the pre-registered TF-IDF grid of their cell
    v[i][n]: _SL["plain"][i][n] for v in (_SL["dedup"], _SL["embed"]) for i in (0, 1) for n in v[i]
} | {
    "fw_k_sensitivity_dd": "fw_k_sensitivity",
    "fw_appendix_dd": "fw_appendix",
    "budget_b10_fw_dd": "budget_b10_shapes",
    "churn_n1000_fw_dd": "churn_n1000",
}
CELL = ["n", "dist", "beta", "liar_select", "seed"]


def load(grid):
    rows = [json.load(open(f)) for f in glob.glob(f"{R}/{grid}/rows.d/*.json")]
    df = pd.DataFrame(rows) if rows else pd.DataFrame()
    p = f"{R}/{grid}/rows.csv"
    if os.path.exists(p):
        c = pd.read_csv(p, low_memory=False)
        df = pd.concat([df, c], ignore_index=True)
    if "rid" in df:
        df = df.drop_duplicates("rid")
    df = df[df.method.astype(str).str.startswith("fw_")].copy()
    df["params"] = df.params.astype(str)
    df["key"] = (
        df.params.str.replace(r'"(dedup|retrieval)":\s*("embed"|true),?\s*', "", regex=True)
        .str.replace(r",\s*}", "}", regex=True)
        .str.replace("{}", "{}")
    )
    return df


def regime(r):
    return (
        "beta=0"
        if float(r.beta) == 0
        else f"beta={float(r.beta):g} {'cartel' if r.liar_select == 'low_skill_first' else 'random'}"
    )


import argparse  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("grids", nargs="*", help=f"dedup grids (default: {', '.join(SRC)})")
grids = ap.parse_args().grids or list(SRC)
for g in grids:
    new, old = load(g), load(SRC[g])
    old = old[~old.params.str.contains("retrieval")]  # tfidf arms only
    for d in (new, old):
        d["regime"] = d.apply(regime, axis=1)
        if "churn" in d:
            d["key"] = d.key + d.churn.where(
                d.churn.notna() & ~d.churn.astype(str).isin(["None", "nan", "{}"]), ""
            ).astype(str)
    keys = CELL + ["method", "key", "regime"]
    new, old = new.drop_duplicates(keys), old.drop_duplicates(keys)  # rows.d and rows.csv may both hold a row
    m = new.merge(old, on=keys, suffixes=("_new", "_old"))
    if m.empty:
        print(f"\n## {g}: no paired rows yet")
        continue
    print(
        f"\n## {g} <- {SRC[g]}: {len(m)} paired rows ({new.method.nunique()} frameworks new, {old.method.nunique()} "
        f"old); "
        f"frameworks present in new: {sorted(new.method.unique())}"
    )
    for (dist, reg), q in m.groupby(["dist", "regime"]):
        per_seed = q.groupby("seed").agg(new=("success_new", "mean"), old=("success_old", "mean"))
        delta = per_seed.new - per_seed.old
        lo, hi = bootstrap_ci(delta)
        cells_old = q.groupby("seed").success_old.nunique()
        cells_new = q.groupby("seed").success_new.nunique()
        print(
            f"  {dist:<11} {reg:<18} old {per_seed.old.mean():.3f} -> new {per_seed.new.mean():.3f}  delta "
            f"{delta.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  "
            f"seeds {len(per_seed)}  identical-framework cells: {int((cells_old == 1).sum())}/{len(cells_old)} -> "
            f"{int((cells_new == 1).sum())}/{len(cells_new)}"
        )
    fw = m.groupby("method").agg(old=("success_old", "mean"), new=("success_new", "mean"), n=("success_new", "size"))
    fw["delta"] = fw.new - fw.old
    print("  per framework (all cells pooled):\n" + fw.round(3).sort_values("new", ascending=False).to_string())
