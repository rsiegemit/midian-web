"""RouterEval `families: kmeans` (opt-in backend_kwargs): task families inferred by KMeans over the shipped prompt
embeddings, fitted on the train (probe) prompts only; the default (subject / dataset labels) stays bit-identical.

Synthetic pools in the on-disk layouts of the leaderboard (5,000-LLM) and LLMRouterBench data keep the tests fast and
data-free; GOLDEN holds default fingerprints computed with the code BEFORE the option existed."""
from __future__ import annotations

import hashlib
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

import midian.backends.routereval as rr
from midian.world import World

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBJECTS = {"anatomy": 60, "astronomy": 55, "virology": 50, "philosophy": 45, "marketing": 40, "nutrition": 35}
N_LB, N_LRB, D = 8, 6, 16


def _blobs(rng, m, d=D, k=3):
    """m embeddings from k well-separated blobs, blob drawn at random (not aligned with any label)."""
    centres = rng.normal(0, 5, (k, d))
    return (centres[rng.integers(0, k, m)] + rng.normal(0, 0.5, (m, d))).astype(np.float32)


def make_data(root, seed=0, text="q", emb_seed=1):
    """Leaderboard + LLMRouterBench pools under root/; returns the DATA path the backend reads. `text` / `seed` change
    prompts and outcomes only, `emb_seed` the embeddings only."""
    rng, erng = np.random.default_rng(seed), np.random.default_rng(emb_seed)
    base = f"{root}/routereval"
    for sub in ("leaderboard_score", "leaderboard_prompt", "leaderboard_embed/leaderboard_old_embed", "router_dataset"):
        os.makedirs(f"{base}/{sub}", exist_ok=True)
    os.makedirs(f"{root}/llmrouterbench", exist_ok=True)
    keys = {s: f"harness_hendrycksTest_{s}_5" for s in SUBJECTS}
    score = {"model": [f"m{i}" for i in range(N_LB)], "data": {}}
    prompts, emb = {}, {}
    E = _blobs(erng, sum(SUBJECTS.values()))
    lo = 0
    for s, m in SUBJECTS.items():
        score["data"][keys[s]] = {"correctness": (rng.random((m, N_LB)) < rng.uniform(.2, .9, N_LB)).astype(np.int8)}
        prompts[keys[s]] = np.array([f"The following are multiple choice questions (with answers) about {s}.\n"
                                     f"{text}{s}{i}" for i in range(m)], dtype=object)
        emb[keys[s]], lo = E[lo:lo + m], lo + m
    for path, obj in ((f"{base}/leaderboard_score/leaderboard_old.pkl", score),
                      (f"{base}/leaderboard_prompt/leaderboard_old_prompt.pkl", prompts),
                      (f"{base}/leaderboard_embed/leaderboard_old_embed/RoBERTa_result.pkl", emb)):
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)
    m = 300
    Eb = _blobs(erng, m)
    np.savez(f"{root}/llmrouterbench/perf_matrix.npz", Y=(rng.random((m, N_LRB)) < .5).astype(np.float32),
             fam=rng.integers(0, 5, m), prompts=np.array([f"{text}{i}" for i in range(m)], dtype=object),
             E=Eb / np.linalg.norm(Eb, axis=1, keepdims=True), models=np.array([f"m{i}" for i in range(N_LRB)]),
             datasets=np.array([f"d{k}" for k in range(5)]))
    return f"{base}/router_dataset"


def world(data, monkeypatch, dataset, K, **kw):
    monkeypatch.setattr(rr, "DATA", data)
    n = N_LB if dataset == "leaderboard_mmlu" else N_LRB
    return World(n=n, K=K, dist="all", beta=0.5, liar_select="low_skill_first", seed=3, backend="routereval",
                 backend_kwargs={"dataset": dataset, "no_repeat": True, **kw})


def fingerprint(w, Q=40):
    b, h = w.backend, hashlib.sha256()
    for x in (w.S, w.D, w.liars, *b._tr, *b._te):
        h.update(np.ascontiguousarray(x).tobytes())
    h.update("|".join(b.families).encode())
    h.update(np.array([(t.family, t.instance) for t in w.tasks(Q)], np.int64).tobytes())
    return h.hexdigest()[:16]


GOLDEN = {"leaderboard_mmlu": "64cbc2ad9c2ff9c1", "llmrouterbench": "08dfbad4de5866c4", "mmlu10": "f6c1287e10baec4a"}


@pytest.mark.parametrize("dataset,K", [("leaderboard_mmlu", 4), ("llmrouterbench", 5)])
def test_default_unchanged(tmp_path, monkeypatch, dataset, K):
    assert fingerprint(world(make_data(tmp_path), monkeypatch, dataset, K)) == GOLDEN[dataset]


@pytest.mark.skipif(not os.path.exists(f"{rr.DATA}/mmlu_router_dataset.pkl"), reason="RouterEval data not staged")
def test_default_unchanged_real_mmlu():
    w = World(n=10, K=16, dist="strong_to_weak", beta=0.5, liar_select="low_skill_first", seed=3, backend="routereval",
              backend_kwargs={"dataset": "mmlu"})
    assert fingerprint(w) == GOLDEN["mmlu10"]


# ------------------------------------------------------------------ families: kmeans
def shipped(data, dataset):
    """prompt text -> its shipped embedding, as make_data wrote it."""
    base = os.path.dirname(data)
    if dataset == "llmrouterbench":
        z = np.load(f"{base}/../llmrouterbench/perf_matrix.npz", allow_pickle=True)
        return dict(zip(z["prompts"], z["E"]))
    P = pickle.load(open(f"{base}/leaderboard_prompt/leaderboard_old_prompt.pkl", "rb"))
    E = pickle.load(open(f"{base}/leaderboard_embed/leaderboard_old_embed/RoBERTa_result.pkl", "rb"))
    return {p: e for k in P for p, e in zip(P[k], E[k])}


def move(data, dataset, prompts, rng):
    """Rewrite the shipped embeddings of `prompts` to far-away random vectors."""
    base = os.path.dirname(data)
    if dataset == "llmrouterbench":
        path = f"{base}/../llmrouterbench/perf_matrix.npz"
        z = {k: v.copy() for k, v in np.load(path, allow_pickle=True).items()}
        m = np.array([p in prompts for p in z["prompts"]])
        z["E"][m] = rng.normal(0, 9, (m.sum(), D))
        np.savez(path, **z)
        return
    path = f"{base}/leaderboard_embed/leaderboard_old_embed/RoBERTa_result.pkl"
    P, E = pickle.load(open(f"{base}/leaderboard_prompt/leaderboard_old_prompt.pkl", "rb")), pickle.load(open(path, "rb"))
    for k in E:
        m = np.array([p in prompts for p in P[k]])
        E[k][m] = rng.normal(0, 9, (m.sum(), D))
    with open(path, "wb") as fh:
        pickle.dump(E, fh)


def labels(rows, m):
    f = np.full(m, -1)
    for k, r in enumerate(rows):
        f[r] = k
    return f


@pytest.mark.parametrize("dataset", ["leaderboard_mmlu", "llmrouterbench"])
def test_kmeans_k_clusters_from_embeddings_only(tmp_path, monkeypatch, dataset):
    """K clusters over the whole pool; the assignment is a function of the embeddings alone (new prompt texts,
    outcomes and subject / dataset labels leave it unchanged, new embeddings change it); S is per inferred family."""
    K = 3
    a = world(make_data(tmp_path / "a"), monkeypatch, dataset, K, families="kmeans").backend
    b = world(make_data(tmp_path / "b", seed=7, text="other "), monkeypatch, dataset, K, families="kmeans").backend
    c = world(make_data(tmp_path / "c", emb_seed=2), monkeypatch, dataset, K, families="kmeans").backend
    assert a.K == K and a.families == [f"cluster{k}" for k in range(K)] and all(len(r) for r in a._tr)
    assert sum(map(len, a._tr + a._te)) == (sum(SUBJECTS.values()) if dataset == "leaderboard_mmlu" else 300)
    same = lambda x, y: all(np.array_equal(p, q) for p, q in zip(x._tr + x._te, y._tr + y._te))   # noqa: E731
    assert same(a, b) and not same(a, c)
    assert np.allclose(a.true_skill(), np.stack([a._Ytr[r].mean(0) for r in a._tr], 1))
    with pytest.raises(ValueError):
        world(make_data(tmp_path / "a"), monkeypatch, dataset, K, families="kmean")


@pytest.mark.parametrize("dataset", ["leaderboard_mmlu", "llmrouterbench"])
def test_kmeans_fitted_without_task_prompts(tmp_path, monkeypatch, dataset):
    """Each test (task) prompt gets the nearest centre of the clusters fitted on the train (probe) prompts; moving every
    test prompt's embedding leaves the train families unchanged."""
    data = make_data(tmp_path)
    b = world(data, monkeypatch, dataset, 3, families="kmeans").backend
    E = shipped(data, dataset)
    Etr, Ete = np.stack([E[p] for p in b._Ptr]), np.stack([E[p] for p in b._Pte])
    ftr, fte = labels(b._tr, len(Etr)), labels(b._te, len(Ete))
    centre = np.stack([Etr[ftr == k].mean(0) for k in range(3)])
    assert np.array_equal(fte, ((Ete[:, None] - centre) ** 2).sum(-1).argmin(1))
    move(data, dataset, set(b._Pte), np.random.default_rng(5))
    b2 = world(data, monkeypatch, dataset, 3, families="kmeans").backend
    assert all(np.array_equal(x, y) for x, y in zip(b._tr, b2._tr))


@pytest.mark.parametrize("real", [False, True])
def test_kmeans_deterministic_across_processes(tmp_path, real):
    """Same families in two processes with different PYTHONHASHSEED and thread counts (real: the 5,000-LLM pool at
    K = 4, where KMeans picked another partition with 4 threads before it was pinned to one)."""
    if real and not os.path.exists(f"{os.path.dirname(rr.DATA)}/leaderboard_embed"):
        pytest.skip("RouterEval leaderboard data not staged")
    data, n, K = (rr.DATA, 5000, 4) if real else (make_data(tmp_path), N_LB, 3)
    code = ("import sys, hashlib; sys.path.insert(0, '.'); import midian.backends.routereval as rr; "
            f"rr.DATA = {data!r}; from midian.world import World; "
            f"w = World(n={n}, K={K}, dist='all', beta=0.0, seed=1, backend='routereval', "
            "backend_kwargs={'dataset': 'leaderboard_mmlu', 'families': 'kmeans'}); b = w.backend; "
            "print(b.families, hashlib.sha256(b''.join(r.tobytes() for r in b._tr + b._te)).hexdigest())")
    outs = {subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": h, "OMP_NUM_THREADS": t}).stdout
            for h, t in (("0", "1"), ("123", "4"))}
    assert len(outs) == 1 and "cluster2" in outs.pop()
