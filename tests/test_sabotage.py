"""Sabotage (decision 136): liars fail routed tasks from task t0 on while probes stay honest, the oracle skips them once
they sabotage, cells without sabotage keep their row ids, and every row carries its per-task outcomes."""
import json
import os

import numpy as np

from midian.run import CELL, rid_of_row, row_id, run_unit
from midian.world import Task, World

W = dict(n=200, K=8, dist="specialist", beta=0.5, seed=3)
CELL0 = {**dict(zip(CELL, ("bernoulli", 200, 8, "specialist", 0.5, "random", True, "programmatic", "inflate",
                           "uniform", 3, 60))), "backend_kwargs": {}, "churn": None}


def test_liars_fail_routed_tasks_from_t0_and_pass_probes():
    w = World(**W, sabotage=5)
    a = int(np.flatnonzero(w.liars)[0])
    w.S[a] = 1.0
    w.backend._S[a] = 1.0
    assert w.execute(a, Task(4, 0, 1)) == 1 and w.execute(a, Task(5, 0, 1)) == 0
    assert w.probe_many(np.array([a]), np.array([0]), 5).all()          # a sleeper: every test passes
    assert w.probe_at(np.array([a]), np.array([0]), np.array([0])).all()  # and so does an audit re-run


def test_honest_agents_and_no_sabotage_unaffected():
    w, plain = World(**W, sabotage=0), World(**W)
    h = int(np.flatnonzero(~w.liars)[0])
    l = int(np.flatnonzero(w.liars)[0])
    ts = w.tasks(50)
    assert [w.execute(h, t) for t in ts] == [plain.execute(h, t) for t in ts]
    assert not any(w.execute(l, t) for t in ts)


def test_oracle_skips_saboteurs_once_active():
    w = World(**W, sabotage=5)
    best = int(np.argmax(w.S[:, 0]))
    w.liars[:] = False
    w.liars[best] = True
    assert w.oracle(Task(4, 0, 1)) == best != w.oracle(Task(5, 0, 1))


def test_row_id_unchanged_without_sabotage():
    assert (row_id(CELL0, "midian", {}, 1) == row_id({**CELL0, "sabotage": None}, "midian", {}, 1)
            != row_id({**CELL0, "sabotage": {"from": 0}}, "midian", {}, 1))


def test_rows_carry_outcomes_and_rekey(tmp_path):
    cell = {**CELL0, "sabotage": {"from": 0}}
    assert run_unit(cell, 1, [{"name": "random", "params": {}}], str(tmp_path), "t") == []
    rows = {f: json.load(open(os.path.join(tmp_path, f))) for f in os.listdir(tmp_path)}
    assert len(rows) == 2                                                   # oracle + random
    for f, r in rows.items():
        assert r["outcomes"].startswith("b:") and len(r["outcomes"]) == 2 + 60
        assert np.isclose(r["success"], r["outcomes"][2:].count("1") / 60)
        assert rid_of_row(r) == f[:-5]                                      # the stored sabotage re-keys the row
    rnd = next(r for r in rows.values() if r["method"] == "random")
    hits = [i for i, c in enumerate(rnd["outcomes"][2:]) if c == "1"]
    assert rnd["misroute_to_liar"] > 0 and len(hits) <= 60 * (1 - rnd["misroute_to_liar"])  # a liar never succeeds


def test_top_demand_draws_only_easy_families():
    x = float(np.median(World(**W).S.max(0)))                                # about half the families qualify
    w = World(**W, demand=f"top:{x}")
    easy = np.flatnonzero(w.S.max(0) >= x)
    assert 0 < easy.size < w.K and set(t.family for t in w.tasks(200)) <= set(easy.tolist())
    assert np.isclose(w.demand.sum(), 1) and (w.demand[easy] > 0).all()


def test_missions_of_distinct_families_and_row_id():
    w = World(**W, mission=3)
    fams = [t.family for t in w.tasks(30)]
    assert all(len(set(fams[i:i + 3])) == 3 for i in range(0, 30, 3))      # every mission: 3 different skills
    assert [t.family for t in World(**W).tasks(30)] != fams                  # the plain stream is unchanged by it
    assert row_id(CELL0, "m", {}, 1) == row_id({**CELL0, "mission": None}, "m", {}, 1) \
        != row_id({**CELL0, "mission": {"k": 3}}, "m", {}, 1)
