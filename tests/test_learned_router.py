"""knn_router with an exact family embedding and k = b reduces to flat_probe_argmax: same probes, same picks."""
import re

import numpy as np

import midian.methods._learned as L
from midian.budget import Budget
from midian.methods.flat_probe_argmax import FlatProbeArgmax
from midian.methods.knn_router import KNNRouter
from midian.world import World


def test_knn_router_equals_flat_with_family_embedding(monkeypatch):
    w = World(60, 8, "specialist", 0.0, seed=3)
    names = list(w.families)
    def fam_onehot(texts):
        E = np.zeros((len(texts), len(names)), np.float32)
        for i, t in enumerate(texts):
            E[i, names.index(re.search(r"family (.+?) \(", t).group(1))] = 1
        return E
    monkeypatch.setattr(L, "embed", fam_onehot)
    flat, knn = FlatProbeArgmax(), KNNRouter()
    w.reset()
    flat.build(w.view(flat.needs), Budget(3))
    w.reset()
    knn.build(w.view(knn.needs), Budget(3))
    tasks = w.tasks(50)
    assert [flat.fetch(t) for t in tasks] == [knn.fetch(t) for t in tasks]


def test_batched_probe_set_is_independent_of_what_ran_before(monkeypatch):
    """Batched path: one encode per probe slot, so whatever budgets the process ran before (the grids' order 3, 1, 5;
    a rerun that starts at 1; 5 alone) every probe set is bit for bit the one encoded from an empty cache, although the
    vectors here depend on the texts they are encoded with. Budget 1 after 3 encodes nothing, 5 only its new slots."""
    w, calls = World(40, 4, "specialist", 0.0, seed=1), []
    def with_call_mates(texts):                                     # like a length-sorted, padded batch
        calls.append(len(texts))
        return np.array([[hash(t) % 997, sum(map(len, texts))] for t in texts], np.float32)
    monkeypatch.setattr(L, "embed", with_call_mates)
    monkeypatch.setattr(L, "_E_CACHE", {})
    monkeypatch.setenv("RTE_EMBED_BATCH", "1")
    def sets(budgets, fresh=False):
        L._E_CACHE.clear()
        del calls[:]
        out = {}
        for b in budgets:
            if fresh:
                L._E_CACHE.clear()
            w.reset()
            out[b] = L.probe_set(w.view(KNNRouter.needs), b)
        return out
    want = sets((3, 1, 5), fresh=True)
    for order, slots in (((3, 1, 5), 5), ((1, 5), 5), ((5, 3, 1), 5), ((1, 3, 1), 3)):
        got = sets(order)
        assert calls == [40 * 4] * slots
        assert all(np.array_equal(x, y) for b in order for x, y in zip(want[b], got[b]))
