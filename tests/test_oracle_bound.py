"""run.bound_line (decision 116) equals the brute-force strict bounds over every agent: "task" = any agent solves the
task, "family" = the best single agent per family over that family's tasks; asking one agent per behaviour and pruning
must not change either. Flat middling skills, so the measured-best agent is often not the realized best."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from midian.run import bound_line, method_specs  # noqa: E402
from midian.world import Task  # noqa: E402

N, K, Q = 60, 3, 90


def case(seed):
    """(world stub, stream, outcome of every agent on every task); agent 2i+1 is a clone of 2i."""
    rng = np.random.default_rng(seed)
    S = rng.uniform(0.2, 0.5, (N, K)).astype(np.float32)
    S[1::2] = S[::2]

    def outcome(a, f, inst):                         # deterministic per (behaviour, family, instance)
        return int(np.random.default_rng([seed, int(a) // 2, int(f), int(inst)]).random() < S[a, f])

    class Backend:
        def execute_many(self, agents, f, inst):
            return np.vectorize(outcome)(*np.broadcast_arrays(np.asarray(agents), np.asarray(f), np.asarray(inst)))

        def behaviour(self, a, f):
            return a // 2

    w = SimpleNamespace(S=S, backend=Backend(), backend_name="llm", liars=np.zeros(N, bool),
                        execute=lambda a, t: outcome(a, t.family, t.instance))
    stream = [Task(i, int(f), int(rng.integers(1 << 30))) for i, f in enumerate(rng.integers(K, size=Q))]
    return w, stream, np.array([[outcome(a, t.family, t.instance) for t in stream] for a in range(N)])


@pytest.mark.parametrize("seed", range(10))
def test_bounds_equal_brute_force(seed):
    w, stream, every = case(seed)
    fam = np.array([t.family for t in stream])
    outs, _, asked = bound_line(w, stream, "task")
    assert outs == every.max(0).tolist() and asked < N * Q
    outs, _, asked = bound_line(w, stream, "family")
    assert [np.sum(np.array(outs)[fam == f]) for f in range(K)] == [every[:, fam == f].sum(1).max() for f in range(K)]
    assert asked < N * Q


def test_a_non_llm_grid_skips_the_bound():
    """Like the LLM-only methods, a non-llm grid (e.g. a bernoulli mirror) drops the bound instead of failing to load
    it as a Method."""
    spec = {"name": "oracle_bound", "params": {"scope": "task"}}
    assert method_specs({"backend": "bernoulli", "methods": [spec]}) == []
    assert method_specs({"backend": "llm", "methods": [spec]}) == [spec]
