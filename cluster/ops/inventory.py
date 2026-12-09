"""Everything on disk and everything missing, in one generated file: ask it before saying a row is missing.
    RTE_DATA=... python cluster/ops/inventory.py
writes $RTE_DATA/INVENTORY.md, inventory_have.tsv and inventory_missing.tsv (same columns and value forms: grep both).
HAVE: every (arm, cell) with rows on disk, pooled over ALL grids: its seeds and the grids holding them. One cell is
often split over several grids (<grid>, <grid>_s4_10, <grid>_fix, va_b_*, mirrors): grep the TSV, never one grid.
MISSING: every planned row not on disk (coverage_gaps.tally over every grid, arm and cell), each classed:
  elsewhere   its row id (same cell, population, arm, seed) is in another grid (named with its tag): not missing
  by design   header tag SUPERSEDED-BY / SMOKE / HIST, a <grid>_norep_cal twin replaced it, or a KNOWN rule
  MISSING     none of the above: a real gap. "near" names grids with the same arm, n, dist, regime, b and seed that
              differ in another cell field (shown), e.g. declared_source: a different cell, not a copy of this one
BEYOND: rows on disk whose (n, seed) no block of their own grid plans (INVENTORY.md lists them; decision 127).
Rows a LOCAL unit is producing (or, on SLURM, a queued job) are counted as in flight, not listed. Values are
normalised (0.0 -> 0, compact JSON); at beta 0 liar_select is "*" (the tag is inert). Read-only: never rewrites
rows.csv (midian.analysis.load does)."""

import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, ROOT)
from cluster.ops.coverage_gaps import R, tally  # noqa: E402
from cluster.ops.inflight import local_units  # noqa: E402
from midian.run import CELL, RTE_DATA, blocks, row_id, seeds  # noqa: E402
from scripts.figures.lib.grids import config, fixes  # noqa: E402

KEY = ["method", "params", *CELL, "churn", "sabotage", "mission", "backend_kwargs"]
LOOSE = ["method", "params", "backend", "n", "dist", "beta", "liar_select", "b", "seed"]
OTHER = [k for k in KEY if k not in LOOSE]
FIXES = set(fixes())
KNOWN = [  # by-design gaps no header tag states: (rule(grid, cell, method, seed), reason)
    (lambda g, c, m, s: g in FIXES and c["beta"] == 0, "fix grids run only their source's beta > 0 cells"),
    (lambda g, c, m, s: g == "declone_n100k_halving" and c["b"] == 5 and s in (2, 3),
     "decision 85: b = 5 on seed 1 only"),
    (lambda g, c, m, s: g == "replay_scale" and m in ("knn_router", "mlp_router") and c["n"] > 10**4,
     "decision 102: kNN / MLP replay rows above n = 10^4 not run (7-14 h per row at 10^4)"),
]


def span(seeds):
    """[1, 2, 3, 5] -> '1-3,5'."""
    out = []
    for x in sorted({int(v) for v in seeds}):
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ",".join(f"{a}-{b}" if b > a else f"{a}" for a, b in out)


def norm(v):
    """One string form for a cell value from a config dict or a CSV / JSON row."""
    if isinstance(v, str) and v[:1] in "{[":
        try:
            v = json.loads(v)
        except ValueError:
            return v  # not JSON (e.g. a bracketed label): kept as stored
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, separators=(",", ":"))
    if v is None or isinstance(v, bool) or v in ("", "nan", "None"):
        return "" if v in (None, "nan", "None") else str(v)
    try:
        f = float(v)
    except ValueError:
        return v
    return str(int(f)) if f.is_integer() else str(f)


def normed(df):
    """KEY + seed columns in norm() form; liar_select "*" at beta 0; empty params / backend_kwargs = {}."""
    for k in KEY + ["seed"]:
        df[k] = df[k].map({v: norm(v) for v in df[k].unique()})
    df.loc[df.beta == "0", "liar_select"] = "*"
    for k in ("params", "backend_kwargs"):
        df.loc[df[k] == "", k] = "{}"
    return df


def rows(grid):
    """KEY + seed + rid of every row of a results dir: rows.csv plus rows.d files not yet consolidated into it."""
    d, parts = f"{R}/{grid}", []
    if os.path.exists(f"{d}/rows.csv"):
        parts.append(pd.read_csv(f"{d}/rows.csv", usecols=lambda c: c in KEY + ["seed", "rid"], dtype=str))
    seen = set(parts[0].rid) if parts and "rid" in parts[0] else set()
    new = {os.path.basename(f)[:-5]: f for f in glob.glob(f"{d}/rows.d/*.json")}
    new = [{**json.load(open(f)), "rid": r} for r, f in new.items() if r not in seen]
    parts += [pd.DataFrame(new)] if new else []
    df = pd.concat(parts) if parts else pd.DataFrame()
    return df.reindex(columns=KEY + ["seed", "rid"]).astype(object).fillna("").assign(grid=grid)


def tags():
    """{grid: its header tag line} from configs/grids/*.yaml."""
    out = {}
    for f in glob.glob(f"{ROOT}/configs/grids/*.yaml"):
        lines = open(f).read().split("\n")
        for i, ln in enumerate(lines):
            m = re.match(r"^  (\w+):", ln)
            if m and lines[i - 1].startswith("  # ["):
                out[m.group(1)] = lines[i - 1][4:]
    return out


def label(tag):
    """'[NUM | SUPERSEDED-BY:x]' from a header tag line."""
    return tag.split("]")[0] + "]"


def classify(grid, cell, method, params, seed, rid_grids, tag_of, grids):
    tag = tag_of.get(grid, "")
    lss = ["random", "low_skill_first"] if cell["beta"] == 0 else [cell["liar_select"]]
    bk = cell.get("backend_kwargs") or {}
    bks = [bk] if bk.get("declone") else [{k: v for k, v in bk.items() if k != "declone"}, {**bk, "declone": 0}]
    ids = {row_id({**cell, "liar_select": ls, "backend_kwargs": v}, method, params, seed) for ls in lss for v in bks}
    where = sorted({g for i in ids for g in rid_grids.get(i, ()) if g != grid})
    if where:
        return "elsewhere: " + "; ".join(f"{g} {label(tag_of[g]) if g in tag_of else '[no tag]'}" for g in where)
    if re.search(r"\b(SUPERSEDED-BY|SMOKE|HIST)\b", label(tag)):
        return "by design: " + label(tag)
    if f"{grid}_norep_cal" in grids:
        return f"by design: superseded by {grid}_norep_cal"
    return next((f"by design: {why}" for rule, why in KNOWN if rule(grid, cell, method, seed)), "MISSING")


def unplanned(have_df, cfg):
    """Rows whose (n, seed) no block of their own grid plans (decision 131; --seeds once wrote such rows, 127)."""
    plan = {g: {(int(n), s) for b in blocks(cfg, g) for n in b["n"] for s in seeds(b["seeds"])}
            for g in set(have_df.grid) if g in cfg["grids"]}
    h = have_df[have_df.grid.isin(plan)]
    return h[[(int(float(n)), int(float(s))) not in plan[g] for g, n, s in zip(h.grid, h.n, h.seed)]]


def near(mdf, have_df):
    """{index of a MISSING row: 'grid (field=value ...)'} for rows on disk sharing its LOOSE key."""
    m = mdf[mdf["class"] == "MISSING"].reset_index()
    j = m.merge(have_df[have_df.method.isin(set(m.method))], on=LOOSE, suffixes=("", "_h"))
    out = defaultdict(set)
    for r in j.to_dict("records"):
        diff = " ".join(f"{k}={r[k + '_h']}" for k in OTHER if r[k] != r[k + "_h"])
        out[r["index"]].add(f"{r['grid_h']} ({diff})")
    return {i: "; ".join(sorted(v)) for i, v in out.items()}


def main():
    cfg, tag, running = config(), tags(), local_units()
    grids = cfg["grids"]
    dirs = sorted(d for d in os.listdir(R) if not d.startswith("_") and os.path.isdir(f"{R}/{d}"))
    have_df = normed(pd.concat([rows(g) for g in dirs], ignore_index=True))
    rid_grids = have_df.groupby("rid").grid.agg(list).to_dict()
    tot, gaps = tally(all_=True)
    miss = [{**{k: norm(v) for k, v in c.items()}, "method": m, "params": norm(p), "seed": s, "grid": g,
             "class": classify(g, c, m, p, s, rid_grids, tag, grids)}
            for (g, m, _, s), rs in gaps.items() for c, p in rs]
    mdf = normed(pd.DataFrame(miss).reindex(columns=["grid", *KEY, "seed", "class"]))
    mdf["near"] = pd.Series(near(mdf, have_df), dtype=object).reindex(mdf.index).fillna("")
    agg = (have_df.groupby(KEY, sort=True)
           .agg(n_seeds=("seed", "nunique"), seeds=("seed", span), grids=("grid", lambda x: ",".join(sorted(set(x)))))
           .reset_index())
    agg.to_csv(f"{RTE_DATA}/inventory_have.tsv", sep="\t", index=False)
    mdf.to_csv(f"{RTE_DATA}/inventory_missing.tsv", sep="\t", index=False)
    real = mdf[mdf["class"] == "MISSING"]
    head = subprocess.run(["git", "-C", ROOT, "describe", "--always", "--dirty"], capture_output=True, text=True)
    md = [f"# Inventory {time.strftime('%Y-%m-%d %H:%M')} (cluster/ops/inventory.py at {head.stdout.strip()}; "
          "do not edit, rerun it)", "",
          "Before saying any row is missing: grep `inventory_have.tsv` for the arm and the cell (all grids pooled).",
          "Classes, value forms and the beta-0 `*`: see the script's docstring.", "",
          f"## Running now ({len(running)} LOCAL units)", ""]
    md += [f"- {g} | {m} | {o} | seed {s} | PIDs {', '.join(p for p, _ in v)}"
           for (g, m, o, s), v in sorted(running.items())]
    md += ["", f"## Real gaps: {len(real)} rows", ""]
    for (g, m, p), x in real.groupby(["grid", "method", "params"]):
        cells = sorted({f"n={r.n} {r.dist} beta={r.beta} {r.liar_select} b={r.b}" for r in x.itertuples()})
        nb = sorted({v for v in x.near if v})
        t = tag.get(g, "?")
        md.append(f"- **{g}** `{label(t)}` read by: {t.split('read by: ')[-1]} | {m} {p}: {len(x)} rows, "
                  f"seeds {span(x.seed)}; {'; '.join(cells[:6])}"
                  + (f" (+{len(cells) - 6} cells)" if len(cells) > 6 else "")
                  + (f"; near: {' | '.join(nb[:3])}" + (f" (+{len(nb) - 3})" if len(nb) > 3 else "") if nb else ""))
    extra = unplanned(have_df, cfg)
    md += ["", f"## Rows beyond the plan: {len(extra)} ((n, seed) no block of their grid plans; not gaps)", ""]
    md += [f"- {g} n={n}: {len(x)} rows, seeds {span(x.seed)}; {', '.join(sorted(set(x.method)))}"
           for (g, n), x in extra.groupby(["grid", "n"])]
    md += ["", "## Every grid: planned vs on disk", "",
           "| grid | tag | planned | on disk | in flight | elsewhere | by design | MISSING |",
           "|---|---|---|---|---|---|---|---|"]
    cls = mdf.assign(k=mdf["class"].str.split(":").str[0]).groupby(["grid", "k"]).size().unstack(fill_value=0)
    for g, (e, d, q) in sorted(tot.items()):
        c = cls.loc[g] if g in cls.index else {}
        md.append(f"| {g} | {tag.get(g, '?').split(';')[0]} | {e} | {d} | {q} | {c.get('elsewhere', 0)} | "
                  f"{c.get('by design', 0)} | {c.get('MISSING', 0)} |")
    arm = (agg.groupby(["method", "params", "backend", "n"], sort=True)
           .agg(cells=("n_seeds", "size"), lo=("n_seeds", "min"), hi=("n_seeds", "max"),
                grids=("grids", lambda x: ",".join(sorted({g for v in x for g in v.split(",")}))))
           .reset_index())
    md += ["", f"## Have, by arm and scale ({len(agg)} (arm, cell) groups in inventory_have.tsv; {len(have_df)} rows, "
           f"{len(dirs)} results dirs)", "", "Seeds = fewest-most over the arm's cells at that n; per-cell: the TSV.",
           "", "| method | params | backend | n | cells | seeds | grids |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.method} | {r.params} | {r.backend} | {r.n} | {r.cells} | {r.lo}-{r.hi} | {r.grids} |"
           for r in arm.itertuples(index=False)]
    open(f"{RTE_DATA}/INVENTORY.md", "w").write("\n".join(md) + "\n")
    print(f"{RTE_DATA}/INVENTORY.md: {len(agg)} have-groups, {len(real)} real gap rows, {len(mdf)} gap rows in all, "
          f"{len(extra)} rows beyond the plan")


if __name__ == "__main__":
    main()
