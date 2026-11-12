"""flat_probe_argmax(index="heap"): the same picks as the published scan, charged as a per-family tournament tree
(fetch = 1 comparison; each online update and each churn re-probe = ceil(log2 n) comparisons)."""
import math

import pytest

from midian.methods.flat_probe_argmax import FlatProbeArgmax
from midian.run import churn_due, run_method
from midian.world import World

N, K, B, Q = 300, 8, 3, 300
CHURN = {"frac": 0.1, "every": 50}


def routed(world, stream, params, churn):
    """run_method's row, plus the agent routed to on each task."""
    seen, ex = [], world.execute
    world.execute = lambda a, t: seen.append(a) or ex(a, t)
    try:
        return run_method(world, stream, {"name": "flat_probe_argmax", "params": params}, B, churn), seen
    finally:
        del world.execute


@pytest.mark.parametrize("churn", [None, CHURN])
@pytest.mark.parametrize("online", [False, True])
def test_heap_routes_as_scan_and_charges_the_tree(online, churn):
    w = World(N, K, "specialist", 0.25, seed=3)
    stream = w.tasks(Q)
    scan, a_scan = routed(w, stream, {"online": online}, churn)
    heap, a_heap = routed(w, stream, {"online": online, "index": "heap"}, churn)
    assert a_heap == a_scan and len(set(a_scan)) > 1
    for k in ("success", "success_by_block", "build_probes", "probes_per_task", "messages_per_task", "hops_per_task"):
        assert heap[k] == scan[k], k
    assert heap["messages_per_task"] == heap["hops_per_task"] == 0
    depth = math.ceil(math.log2(N))
    events = sum(churn_due(churn, i) for i in range(Q))
    rep = heap.get("repair_comparisons_per_event", 0)
    if churn:
        assert heap["repair_probes_per_event"] == scan["repair_probes_per_event"]
        assert rep == heap["repair_probes_per_event"] / B * depth          # |arrived| * K * ceil(log2 n)
        assert scan["repair_comparisons_per_event"] == 0
    assert scan["comparisons_per_task"] == N
    assert heap["comparisons_per_task"] * Q == Q * (1 + online * depth) + events * rep


def test_params():
    assert FlatProbeArgmax(online=True).params == {"online": True}            # the default is not stored: row ids keep
    assert FlatProbeArgmax(index="heap").params == {"online": False, "index": "heap"}
    with pytest.raises(ValueError):
        FlatProbeArgmax(index="tree")
