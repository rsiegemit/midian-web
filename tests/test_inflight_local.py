"""cluster/ops: a LOCAL unit counts once even after it forks (inflight.local_units), and inventory.classify finds a row
in another grid only when it is the same population (declone) and treats the beta-0 liar_select tag as inert."""
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cluster.ops.inflight import local_units  # noqa: E402
from cluster.ops.inventory import classify  # noqa: E402
from midian.run import row_id  # noqa: E402

FORK = "import os, time; os.fork(); time.sleep(30)"


def test_forked_worker_is_not_a_second_copy():
    argv = [sys.executable, "-c", FORK, "midian.run", "--grid", "g_test", "--methods", "m", "--only", "beta=0",
            "--seeds", "7"]
    p = subprocess.Popen(argv, start_new_session=True)  # own process group: parent + forked child
    try:
        for _ in range(50):  # wait until the child exists, so the check is not vacuous
            if open(f"/proc/{p.pid}/task/{p.pid}/children").read().strip():
                break
            time.sleep(0.1)
        assert local_units()[("g_test", "m", "beta=0", "7")] == [(str(p.pid), "LOCAL")]
    finally:
        os.killpg(p.pid, signal.SIGKILL)


def test_classify_matches_only_the_same_population():
    cell = {"backend": "llm", "n": 100, "K": 16, "dist": "specialist", "beta": 0.0, "liar_select": "random",
            "collude": True, "declared_source": "self_described", "lie_mode": "inflate", "demand": "uniform", "b": 3,
            "Q": 300, "backend_kwargs": {}, "churn": None}
    rid = lambda **kw: row_id({**cell, **kw}, "midian", {}, 1)
    cls = lambda c, have: classify("g", c, "midian", {}, 1, {i: ["other"] for i in have},
                                  {"g": "[NUM] x; read by: none", "other": "[FIG:A,E] o; read by: bar_figs"}, {})
    plain = rid(liar_select="low_skill_first", backend_kwargs={"declone": 0})
    assert cls(cell, [plain]) == "elsewhere: other [FIG:A,E]"  # declone 0 = default; beta 0: either tag
    assert cls({**cell, "backend_kwargs": {"declone": 36}}, [plain]) == "MISSING"   # a de-cloned row is not plain
    assert cls({**cell, "beta": 0.5}, [rid(beta=0.5, liar_select="low_skill_first")]) == "MISSING"
    big = {**cell, "backend": "replay", "n": 100000}  # decision 102: replay_scale kNN / MLP stop at n = 10^4
    assert classify("replay_scale", big, "mlp_router", {}, 1, {}, {}, {}).startswith("by design: decision 102")
    assert classify("replay_scale", {**big, "n": 10000}, "mlp_router", {}, 1, {}, {}, {}) == "MISSING"
