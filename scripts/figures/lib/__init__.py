"""Shared figure library: paths, the figure-CSV publishing and the reference-line panels' main() here; figspec (style,
names, colours), pools, rows, stats, regimes, grids, exclusions, legend_rank (opt-in), seed_tables. No module draws,
reads data or changes matplotlib state at import (figspec selects the Agg backend)."""

import argparse
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
AGG = os.path.join(ROOT, "results", "aggregates")  # the CSVs every paper figure is drawn from (make_all --from-csv)
DRAW = os.path.join(AGG, "figures")  # per figure: <name>.csv, its display list <name>.draw.csv, its lines in refs.csv
# Opt-in: RTE_SEEDS_4_10=1 is the 10-seed build: it pools every seed mirror (grids.TEN = S4_10 + S_TO_10) into the
# figures and writes each one it changes as <name>_new, next to the originals, which are never replaced.
SEEDS_4_10 = os.environ.get("RTE_SEEDS_4_10") == "1"
# Opt-in on top of it: RTE_DD_NEW=1 also draws TF-IDF + dedup as the TF-IDF shortlist and drops plain TF-IDF
# (pools.source; their grids: grids.twins), and writes every figure as <name>_dd_new, beside the originals and *_new.
DD_NEW = os.environ.get("RTE_DD_NEW") == "1"
# Opt-in, alone: RTE_DECLONE_NEW=1 draws A (b = 3), E, F, G from the de-cloned live populations (grids.DECLONE) in
# place of the plain ones, TF-IDF + dedup as the TF-IDF shortlist (pools.source), as <name>_declone_new.
DECLONE_NEW = os.environ.get("RTE_DECLONE_NEW") == "1"
if DECLONE_NEW and (SEEDS_4_10 or DD_NEW):
    raise SystemExit("RTE_DECLONE_NEW=1 is a build of its own: unset RTE_SEEDS_4_10 and RTE_DD_NEW")
if DD_NEW and not SEEDS_4_10:
    raise SystemExit("RTE_DD_NEW=1 is the RTE_SEEDS_4_10=1 build plus the dedup swap: set RTE_SEEDS_4_10=1 too")
NEW_MATRIX = "_new" if SEEDS_4_10 else ""  # the scale matrices hold no framework rows: the dedup build reads *_new
NEW = "_declone_new" if DECLONE_NEW else "_dd_new" if DD_NEW else NEW_MATRIX


def refuse_declone():
    """The scripts outside the RTE_DECLONE_NEW=1 build (A at b = 3, E, F, G: make_all's four steps) refuse the flag."""
    if DECLONE_NEW:
        raise SystemExit("RTE_DECLONE_NEW=1 draws A, E, F and G only (make_all): unset it to run this script")


def fig_out(path=None):
    """Where the paper figures go: `path`, else $RTE_FIG_OUT, else figures/paper; created."""
    out = path or os.environ.get("RTE_FIG_OUT") or os.path.join(ROOT, "figures", "paper")
    os.makedirs(out, exist_ok=True)
    return out


def publish(name, out, rec, dl=None, refs=None):
    """A figure's CSV `rec` to <out>/<name>.csv and DRAW/<name>.csv, its display list `dl` to DRAW/<name>.draw.csv, and
    its reference lines `refs` (column figure = name) in place of its old rows of DRAW/refs.csv."""
    os.makedirs(DRAW, exist_ok=True)
    rec.to_csv(f"{out}/{name}.csv", index=False)
    rec.to_csv(f"{DRAW}/{name}.csv", index=False)
    if dl is not None:
        dl.to_csv(f"{DRAW}/{name}.draw.csv", index=False)
    if refs is not None:
        p = f"{DRAW}/refs.csv"
        old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=refs.columns)
        pd.concat([old[old.figure != name], refs], ignore_index=True).to_csv(p, index=False)


def republish(name, out, refs=False):
    """--from-csv: DRAW/<name>.csv copied to <out>; returns it (and, with `refs`, its rows of DRAW/refs.csv)."""
    shutil.copyfile(f"{DRAW}/{name}.csv", f"{out}/{name}.csv")
    rec = pd.read_csv(f"{DRAW}/{name}.csv")
    if not refs:
        return rec
    r = pd.read_csv(f"{DRAW}/refs.csv")
    return rec, r[r.figure == name]


def panel_main(doc, name, needs, compute, render, argv=None):
    """main() of a panel with reference lines (lie_max_fig, lie_max_shortlists): compute(out) -> (rec, refs), published,
    or with --from-csv republished; then render(rec, refs, out). `needs`: the csv <out> must hold."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", help=f"output directory (default: $RTE_FIG_OUT or figures/paper); must hold {needs}")
    p.add_argument("--from-csv", action="store_true", help="redraw from results/aggregates/figures only")
    a = p.parse_args(argv)
    refuse_declone()
    out = fig_out(a.out)
    if a.from_csv:
        rec, refs = republish(name, out, refs=True)
    else:
        rec, refs = compute(out)
        publish(name, out, rec, refs=refs)
    render(rec, refs, out)
