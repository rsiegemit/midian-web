"""Team missions and recovery from the per-task `outcomes` of the team grids (decision 136; configs/grids/teams.yaml).

    python scripts/analysis/teams.py [grid ...]       # default: every teams_* grid with rows; markdown to stdout

A mission is k consecutive tasks of the paired stream (every method saw the same stream). `all`: the mission succeeds
only if every part is right (one bad seat sinks it); `any`: one right part suffices (the redundant control, where trust
matters least). Mission success rate (MSR) is the mean over missions, then the mean over seeds with a 95% seed-bootstrap
CI. Grids with sabotage from t0 > 0 also get the recovery table: MSR (k = 3, seed mean) before the cartel defects (tasks
t0/2..t0) and in 200-task blocks after it; the dip (before minus the worst block); "no dip" when no block falls more
than 5 points, else the first of two consecutive blocks back within 5 points (a block holds about 330 missions over
5 seeds, so its MSR is good to roughly +/-0.03). `learns` marks the arms whose routing reacts to failed tasks
(an online observe); the others cannot recover by construction. Arms are listed in a fixed order (oracle first, then
alphabetical), never ranked; route_to_k_majority executes three agents per task (majority vote), every other arm one.
Writes teams_missions.csv (and teams_recovery.csv) beside each grid's rows."""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from midian.methods import load_method
from midian.methods.base import Method
from scripts.figures.lib.rows import RESULTS, label, read_rows
from scripts.figures.lib.stats import ci

KS, BLOCK, MARGIN = (1, 2, 3, 5), 200, 0.05
REGIME = ["n", "demand", "beta", "liar_select", "churn", "sabotage", "mission"]


def parts(bits: str) -> np.ndarray:
    """A row's per-task outcomes ("b:0110...") as a 0/1 array in stream order."""
    return np.frombuffer(bits[2:].encode(), np.uint8) - ord("0")


def msr(o: np.ndarray, k: int, rule: str = "all") -> float:
    """Mission success rate over consecutive missions of k parts (a short tail is dropped)."""
    x = o[:len(o) // k * k].reshape(-1, k)
    return float((x.all(1) if rule == "all" else x.any(1)).mean())


def learns(method: str, params: str) -> bool:
    """Does the arm's routing react to task outcomes (an observe that updates it)? The oracle knows the saboteurs."""
    if method == "oracle":
        return True
    cls = load_method(method)
    return cls.observe is not Method.observe and bool(getattr(cls(**json.loads(params or "{}")), "online", True))


def load(grid: str) -> pd.DataFrame:
    df = read_rows(grid)
    if df.empty or "outcomes" not in df:
        return pd.DataFrame()
    df = df.drop_duplicates("rid").dropna(subset=["outcomes"])
    df["arm"] = [label(m, p) for m, p in zip(df.method, df.params.astype(str))]
    df["learns"] = [learns(m, p) for m, p in zip(df.method, df.params.astype(str))]
    for c in ("churn", "sabotage", "mission"):
        df[c] = df[c].fillna("").astype(str) if c in df else ""
    return df


def missions(df: pd.DataFrame) -> pd.DataFrame:
    o = [parts(b) for b in df.outcomes]
    cols = {f"all_k{k}": [msr(x, k) for x in o] for k in KS} | {"any_k3": [msr(x, 3, "any") for x in o]}
    # missions of k DISTINCT families (World.mission): the all-parts rate at the stream's own k
    cols["skills"] = [msr(x, json.loads(m)["k"]) if m else np.nan for x, m in zip(o, df.mission)]
    cols["probes_per_task"] = df.probes_per_task.to_numpy()      # run-time probes: not budget-matched when > 0
    per = df[REGIME + ["arm", "learns", "seed"]].assign(**cols)
    out = []
    for key, g in per.groupby(REGIME + ["arm", "learns"], dropna=False):
        row = dict(zip(REGIME + ["arm", "learns"], key), seeds=g.seed.nunique())
        for c in cols:
            s = g.set_index("seed")[c]
            lo, hi = ci(s)
            row |= {c: s.mean(), f"{c}_lo": lo, f"{c}_hi": hi}
        out.append(row)
    return pd.DataFrame(out)


def recovery(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(REGIME + ["arm", "learns"], dropna=False):
        t0 = json.loads(key[REGIME.index("sabotage")])["from"]
        o = [parts(b) for b in g.outcomes]
        mission = lambda lo, hi: float(np.mean([msr(x[lo:hi], 3) for x in o]))      # per seed, then the seed mean
        pre = mission(t0 // 2, t0)
        post = [mission(lo, lo + BLOCK) for lo in range(t0, len(o[0]) - BLOCK + 1, BLOCK)]
        ok = [v >= pre - MARGIN for v in post]
        back = next((i for i in range(len(ok) - 1) if ok[i] and ok[i + 1]), None)
        out.append(dict(zip(REGIME + ["arm", "learns"], key), seeds=g.seed.nunique(), pre=pre, dip=pre - min(post),
                        **{f"post_{i * BLOCK}-{(i + 1) * BLOCK}": v for i, v in enumerate(post)},
                        recovered_by="no dip" if all(ok) else f"{(back + 1) * BLOCK} tasks" if back is not None
                        else "not recovered"))
    return pd.DataFrame(out)


def show(t: pd.DataFrame, cols, title: str) -> None:
    print(f"\n### {title}\n")
    for key, g in t.groupby([c for c in REGIME if c in t], dropna=False):
        print(f"**{', '.join(f'{c}={v}' for c, v in zip(REGIME, key) if v not in ('', None))}**\n")
        g = g.assign(_o=(g.arm != "oracle")).sort_values(["_o", "arm"])           # fixed order: oracle, then a-z
        print(g.set_index("arm")[["learns"] + cols].round(3).to_markdown() + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="*")
    a = ap.parse_args()
    names = a.grids or sorted(os.path.basename(d) for d in glob.glob(f"{RESULTS}/teams_*"))
    for g in names:
        df = load(g)
        if df.empty:
            print(f"{g}: no rows with per-task outcomes", file=sys.stderr)
            continue
        t = missions(df)
        t.to_csv(f"{RESULTS}/{g}/teams_missions.csv", index=False)
        show(t, [f"all_k{k}" for k in KS] + ["any_k3"] + (["skills"] if t.skills.notna().any() else [])
             + ["probes_per_task"],
             f"{g}: mission success (all parts right; any-part control; skills = missions of distinct families)")
        late = df[df.sabotage.map(lambda s: s.startswith("{") and json.loads(s)["from"] > 0)]
        if not late.empty:
            r = recovery(late)
            r.to_csv(f"{RESULTS}/{g}/teams_recovery.csv", index=False)
            show(r, ["pre", "dip"] + [c for c in r if c.startswith("post_")] + ["recovered_by"],
                 f"{g}: recovery after the cartel defects (MSR, missions of 3)")


if __name__ == "__main__":
    main()
