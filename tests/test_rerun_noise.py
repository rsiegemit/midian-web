"""bernoulli backend_kwargs rerun_noise q (2026-11-11 review): an audit's re-run (World.probe_at) of a stochastic agent
is, with probability q, an independent draw at the agent's skill instead of the recorded outcome."""
import numpy as np
import pytest

from midian.budget import Budget
from midian.methods.sequential_halving import SequentialHalving
from midian.world import World

REPS = 20


def world(q=None, seed=4):
    return World(200, 8, "specialist", 0.0, seed=seed, backend_kwargs=None if q is None else {"rerun_noise": q})


def cells(w):
    """Every instance k < REPS of every (agent, family), broadcast to (n, K, REPS)."""
    return np.broadcast_arrays(np.arange(w.n)[:, None, None], np.arange(w.K)[None, :, None], np.arange(REPS))


def probe_and_rerun(w):
    """Probe every cell REPS times, then re-run every instance: (recorded, re-run), both (n, K, REPS)."""
    w.reset()
    a, f, k = cells(w)
    rec = w.probe_many(a[..., 0], f[..., 0], REPS)
    return rec, w.probe_at(a, f, k)


def test_q0_is_today_and_noise_touches_only_reruns():
    w0 = world()
    rec0, re0 = probe_and_rerun(w0)
    assert np.array_equal(re0, rec0)                                  # today: a re-run is the recorded outcome
    for q in (0, 0.0):
        rec, re = probe_and_rerun(world(q))
        assert np.array_equal(rec, rec0) and np.array_equal(re, rec0)
    w1 = world(1)
    rec1, re1 = probe_and_rerun(w1)
    assert np.array_equal(rec1, rec0) and not np.array_equal(re1, rec0)   # first-time probes unchanged
    stream = w0.tasks(500)
    assert [w1.execute(t.id % w1.n, t) for t in stream] == [w0.execute(t.id % w0.n, t) for t in stream]


@pytest.mark.parametrize("q", [0.5, 1.0])
def test_reruns_disagree_at_q_2p_1_minus_p(q):
    w = world(q)
    rec, re = probe_and_rerun(w)
    dis, S = (rec != re).mean(-1), w.S.astype(float)
    for good in (S < 0.5, S >= 0.5):                                  # specialist: weak and strong families
        assert abs(dis[good].mean() - q * (2 * S * (1 - S))[good].mean()) < 0.015


def test_reruns_are_seeded_and_run_order_free():
    _, re = probe_and_rerun(world(0.5))
    w = world(0.5)
    m = SequentialHalving(peer_reported=True, audit=0.2)               # another method's audits re-run first
    w.reset()
    m.build(w.view(m.needs), Budget(3))
    a, f, k = (x.ravel() for x in cells(w))
    perm = np.random.default_rng(0).permutation(a.size)
    assert np.array_equal(w.probe_at(a[perm], f[perm], k[perm]), re.ravel()[perm])
    assert np.array_equal(probe_and_rerun(w)[1], re)
    assert not np.array_equal(probe_and_rerun(world(0.5, seed=5))[1], probe_and_rerun(world(seed=5))[1])


def test_rows_count_excluded_reporters_by_truth():
    """Audited arms' rows say how many honest reporters and how many liars the audits excluded; without re-run noise no
    honest reporter is ever excluded, with it some are."""
    from midian.run import run_method
    from midian.world import World
    spec = {"name": "midian", "params": {}}
    w = World(300, 4, "specialist", 0.5, seed=3, liar_select="low_skill_first")
    r = run_method(w, w.tasks(100), spec, 3)
    assert r["excluded_honest"] == 0 and r["excluded_liars"] > 0
    w = World(300, 4, "specialist", 0.0, seed=3, backend_kwargs={"rerun_noise": 1.0})
    assert run_method(w, w.tasks(100), spec, 3)["excluded_honest"] > 0
    assert "excluded_honest" not in run_method(w, w.tasks(100), {"name": "flat_probe_argmax", "params": {}}, 3)
    sh = {"name": "sequential_halving", "params": {"peer_reported": True, "audit": True}}
    assert run_method(w, w.tasks(100), sh, 3)["excluded_honest"] > 0
    assert "excluded_honest" not in run_method(w, w.tasks(100), {**sh, "params": {"peer_reported": True}}, 3)
