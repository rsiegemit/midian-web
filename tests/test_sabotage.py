"""Sabotage (decision 136): liars fail routed tasks from task t0 on while probes stay honest, the oracle skips them once
they sabotage, cells without sabotage keep their row ids, and every row carries its per-task outcomes."""
import json
import os

import numpy as np
import pytest

from midian.budget import Budget
from midian.methods import load_method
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


TEAM_ARMS = [("midian", {}), ("midian", {"audit": False, "verify": False}), ("midian", {"online": False}),
             ("midian", {"verify": False}), ("midian", {"audit": False}),
             ("midian", {"repair": "verify"}), ("flat_probe_argmax", {}), ("flat_probe_argmax", {"online": True}),
             ("declared_argmax", {}), ("declared_softmax", {}),
             ("cnp_self_bid", {}), ("ucb_per_family", {}), ("thompson_per_family", {}), ("warm_start_bandit", {}),
             ("sequential_halving", {"peer_reported": True}),
             ("sequential_halving", {"peer_reported": True, "audit": True}), ("random", {})]


def test_team_waves_one_role_per_agent(monkeypatch):
    """Decision 143: within a wave of k * missions tasks no agent is picked twice (every team-capable arm and the
    oracle line); an arm without team support fails loudly instead of reusing an agent."""
    from midian import run
    w, wave = World(**{**W, "beta": 0.33}, mission=3), 3 * 20
    stream, seen = w.tasks(240), []
    real = World.execute
    monkeypatch.setattr(World, "execute", lambda self, a, t: seen.append((t.id // wave, a)) or real(self, a, t))
    run.oracle_line(w, stream, None, wave)
    for name, params in TEAM_ARMS:
        run.run_method(w, stream, {"name": name, "params": params}, 3, None, wave)
    assert len(seen) == 240 * (len(TEAM_ARMS) + 1)
    for j in range(0, len(seen), 240):
        run_ = seen[j:j + 240]
        assert all(len({a for x, a in run_ if x == k}) == wave for k in range(4)), (j, TEAM_ARMS[j // 240 - 1:])
    with pytest.raises(RuntimeError, match="no team-wave support"):
        run.run_method(w, stream, {"name": "verify_on_claim", "params": {}}, 3, None, wave)


@pytest.mark.parametrize("name,params", [("midian", {"online": False, "repair": "verify"}),
                                         ("midian", {"online": False, "verify": False}),
                                         ("sequential_halving", {"peer_reported": True, "audit": True})])
def test_team_waves_free_agents_return(name, params):
    """Freeing a wave's team gives each family its pre-wave pick back, or (MIDIAN repair=verify) a verified agent the
    verification preferred: an unverified cohort mate never keeps a verified holder's family (review 12-08)."""
    w = World(**{**W, "beta": 0.33})
    m = load_method(name)(**params)
    v = w.view(m.needs)
    v.busy = np.zeros(w.n, bool)
    w.reset()
    m.build(v, Budget(3))
    tasks = [Task(f, f, 0) for f in range(w.K)]
    before = [m.fetch(t) for t in tasks]
    team = np.unique(before)
    v.busy[team] = True
    m.busy(team)
    assert not v.busy[[m.fetch(t) for t in tasks]].any()
    v.busy[:] = False
    m.busy(team)
    after = [m.fetch(t) for t in tasks]
    if params.get("repair") == "verify":
        assert all(a == b or m.k[a, f] > m.b for f, (a, b) in enumerate(zip(after, before)))
    else:
        assert after == before


def test_team_waves_row_id_and_no_wave_unchanged():
    m = {"k": 3, "wave": 20}
    assert row_id({**CELL0, "mission": {"k": 3}}, "m", {}, 1) != row_id({**CELL0, "mission": m}, "m", {}, 1)


def test_busy_agent_leaves_other_families_alone():
    """MIDIAN as published: a busy agent's leaf re-picks only the families it holds there; every other family keeps its
    root pick while it is busy and after it is free again (review 12-08: an all-family re-pick moved 4 of 16). The
    held ones may pass to an unverified mate for good (repair="all", as at churn)."""
    w = World(**{**W, "beta": 0.33})
    m = load_method("midian")(online=False)
    v = w.view(m.needs)
    v.busy = np.zeros(w.n, bool)
    w.reset()
    m.build(v, Budget(3))
    tasks = [Task(f, f, 0) for f in range(w.K)]
    before = [m.fetch(t) for t in tasks]
    a = before[0]
    leaf = m.leaf_of[a]
    held = m.leaves[leaf][m.best[0][leaf]] == a
    v.busy[a] = True
    m.busy(a)
    during = [m.fetch(t) for t in tasks]
    v.busy[a] = False
    m.busy(a)
    after = [m.fetch(t) for t in tasks]
    others = [f for f in range(w.K) if not held[f]]
    assert a not in during and [during[f] for f in others] == [after[f] for f in others] == [before[f] for f in others]


def test_reserve_keeps_build_plus_run_time_within_budget():
    """Decision 146: MIDIAN{repair: verify, reserve: 1} at b = 3 keeps 1 level-0 probe per cell; build (w/o audits)
    plus run-time verification stay within n*K*b, run time spends exactly what the pool loses, and once it is empty
    replacements are unverified (as published) instead of probed."""
    w = World(**{**W, "beta": 0.5})
    m = load_method("midian")(online=False, audit=False, repair="verify", reserve=1)
    v = w.view(m.needs)
    v.busy = np.zeros(w.n, bool)
    w.reset()
    m.build(v, Budget(3))
    build, pool = w.ledger.probes, m.pool
    assert m.b == 1 and pool == w.n * w.K and build + pool <= w.n * w.K * 3
    tasks = [Task(f, f, 0) for f in range(w.K)]
    for _ in range(w.n // w.K):                       # keep every wave's team busy: replacements reach deep
        team = np.setdiff1d([m.fetch(t) for t in tasks], np.flatnonzero(v.busy))
        v.busy[team] = True
        m.busy(team)
    assert 0 <= m.pool < m.e and w.ledger.probes - build == pool - m.pool
    with pytest.raises(ValueError, match="leaves level 0 no probe"):
        load_method("midian")(repair="verify", reserve=2).build(w.view(m.needs), Budget(3))
    for bad in (-1, 0.5, True):
        with pytest.raises(ValueError, match="needs an int >= 0"):
            load_method("midian")(repair="verify", reserve=bad)
