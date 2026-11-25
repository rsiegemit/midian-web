"""Walltime for one framework unit: 1.5 x the measured p95 runtime of that (population size, framework), from
results/job_sizing.csv (rebuilt from sacct). Rule (JDS, 2026-09-22): never a flat multi-day limit -- a flat 1-3 day
limit on jobs whose median is minutes used 16 % of allocated time. p95s that sat at the old 24 h cap are censored, so
those get 2 x p95. A grid that already has rows gets at least 1.5 x the p95 of that method's own cells (build +
tasks): the table is per size only, and a 10^5 MIDIAN-cohort cell runs ~2-4 h. Floor 1 h, cap 3 days. Durations track
FLEET LOAD, so rebuild the table when the fleet changes.
    python cluster/slurm/job_time.py fw_live_n1000_sota fw_camel_workforce  ->  2-00:00:00"""

import re
from functools import cache
from pathlib import Path

import pandas as pd


def minutes(grid: str, method: str) -> int:
    from midian.config import RTE_DATA

    t = pd.read_csv(f"{RTE_DATA}/results/job_sizing.csv")
    size = (re.search(r"fw_live_(n\d+k?)", grid) or [None, None])[1]
    row = t[(t["size"] == size) & (t["method"] == method)]
    if row.empty:  # unmeasured combination: the largest p95 seen for that size
        row = t[t["size"] == size].nlargest(1, "p95")
    p95 = float(row.p95.iloc[0]) if len(row) else 720.0
    m = 2.0 * p95 if p95 >= 0.95 * 1440 else 1.5 * p95  # censored at the old 1-day cap
    rows = Path(f"{RTE_DATA}/results/{grid}/rows.csv")  # the grid's own cells, when it has some (decision 42)
    if rows.exists():
        m = max(m, own_p95(str(rows), rows.stat().st_mtime).get(method, 0))
    return int(min(max(m, 60), 4320))


@cache  # per file version: a launcher plans thousands of units and must not reread a large rows.csv for each
def own_p95(path: str, mtime: float) -> dict:
    """{method: 1.5 x p95 minutes of its cells (build + tasks)} of one rows.csv."""
    r = pd.read_csv(path, usecols=["method", "Q", "wall_clock_build", "wall_clock_per_task_total"])
    t = (r.wall_clock_build + r.wall_clock_per_task_total * r.Q) / 60
    return (1.5 * t.groupby(r["method"]).quantile(0.95)).to_dict()


def slurm(m: int) -> str:
    d, r = divmod(m, 1440)
    h, mm = divmod(r, 60)
    return f"{d}-{h:02d}:{mm:02d}:00" if d else f"{h:02d}:{mm:02d}:00"


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid")
    ap.add_argument("method")
    a = ap.parse_args()
    print(slurm(minutes(a.grid, a.method)))
