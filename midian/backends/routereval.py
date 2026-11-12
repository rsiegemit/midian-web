"""RouterEval backend: a candidate pool of REAL LLMs from RouterEval (Huang et al. 2025) with their recorded per-prompt
scores, inside our World — so every method, the report channel and the liars run on real outcomes at n up to 1,000.

Agents = the m = n LLMs of one of RouterEval's hard-setting pools (`dataset`; the grid's `dist` axis names the pool:
all_strong, all_weak or strong_to_weak). Families = the K largest MMLU subjects named in the prompt text (or, on
datasets without subjects, K KMeans clusters of their RoBERTa prompt embeddings). Probes = index-seeded TRAIN prompts
of the family (a fresh one per (agent, family, k), like the llm backend's instances); tasks = TEST prompts of the
family. `families: kmeans` (opt-in): families are INFERRED, no subject or dataset label is read: K KMeans clusters
(fixed seed) of the shipped prompt embeddings, fitted on the train (probe) prompts only and applied to the test (task)
prompts, over the whole pool (the leaderboard pool: all 57 subjects, on RouterEval's RoBERTa vectors).
True skill S[a, f] = the agent's mean train score on the family (used for the oracle and liar selection only; never
shown to a method). Declarations = noisy_declared(S) (no self-descriptions exist here; programmatic and
self_described are the honest control, as in replay; `calibrated` draws the live self-rating pattern).
`text(f, inst)` returns the prompt, so knn_router / mlp_router run unchanged. `no_repeat: true`: World.tasks visits
each (family, test prompt) at most once (task instance = the prompt's index in the family's test rows); default:
instance % pool, with repeats. `shuffle: true`: agents are a per-seed permutation of the pool, so lowest-index
tie-breaks are random.
Data: $RTE_DATA/data/routereval/router_dataset/<dataset>_router_dataset.pkl (built by the data scripts, see
docs/reproducing.md)."""
from __future__ import annotations

import os
import pickle
import re

import numpy as np

from ..config import RTE_DATA
from ..stable_hash import stable_seed_32
from . import declared_for

DATA = os.path.join(RTE_DATA, "data", "routereval", "router_dataset")
SUBJECT = re.compile(r"questions \(with answers\) about (.+?)\.")


def _kmeans(Etr, Ete, K):
    """K KMeans clusters (fixed seed) fitted on the train prompt embeddings only, applied to the test prompts; returns
    train/test family ids and names. One thread: KMeans' float32 sums move with the thread count (on the 5,000 pool at
    K = 4, OMP_NUM_THREADS = 4 picked another partition, inertia within 1e-5 of the 1-thread one)."""
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        km = KMeans(n_clusters=K, random_state=0, n_init=10).fit(np.asarray(Etr))
        return km.labels_, km.predict(np.asarray(Ete)), [f"cluster{k}" for k in range(K)]


class RouterEvalBackend:
    def __init__(self, n: int, K: int, dist: str, seed: int, rng, dataset: str = "mmlu",
                 no_repeat: bool = False, shuffle: bool = False, families: str | None = None, **_):
        if families not in (None, "kmeans"):
            raise ValueError(f"families: kmeans, or absent for the subject / dataset labels; got {families!r}")
        self.n, self.dist, self.seed, self.no_repeat = int(n), dist, int(seed), bool(no_repeat)
        if dataset == "llmrouterbench":
            # LLMRouterBench performance setting: 20 models × 15 datasets (perf_matrix.npz, see docs/reproducing.md)
            z = np.load(os.path.join(os.path.dirname(DATA), "..", "llmrouterbench", "perf_matrix.npz"),
                        allow_pickle=True)
            Y, fam, P, E = z["Y"], z["fam"], list(z["prompts"]), z["E"].astype(np.float32)
            rng0 = np.random.default_rng(0)
            perm = rng0.permutation(len(Y))
            cut = int(0.7 * len(Y))
            tr_i, te_i = perm[:cut], perm[cut:]
            Ytr, Yte = (Y[tr_i] >= 0.5).astype(np.int8), (Y[te_i] >= 0.5).astype(np.int8)
            Ptr, Pte, ftr, fte = [P[i] for i in tr_i], [P[i] for i in te_i], fam[tr_i], fam[te_i]
            names = [str(x) for x in z["datasets"]][:int(K)]
            self._Etr, self._Ete = E[tr_i], E[te_i]
            if families:
                ftr, fte, names = _kmeans(self._Etr, self._Ete, int(K))
            assert self.n == Y.shape[1], f"n must be {Y.shape[1]} for the llmrouterbench pool"
            self.model_names = [str(m) for m in z["models"]]
        elif dataset == "leaderboard_mmlu":
            # ALL 5,000 leaderboard LLMs on MMLU (their leaderboard_score, 57 subjects)
            Ytr, Yte, Ptr, Pte, ftr, fte, names, self._Etr, self._Ete = self._leaderboard(int(K), families)
            assert self.n == Ytr.shape[1], f"n must be {Ytr.shape[1]} for the leaderboard pool"
            self.model_names = [f"llm{i}" for i in range(self.n)]
        else:
            d = pickle.load(open(f"{DATA}/{dataset}_router_dataset.pkl", "rb"))
            assert int(n) in d["hard"], f"n={n} is not a RouterEval pool size {list(d['hard'])}"
            c = d["hard"][int(n)][dist]                                  # the grid's `dist` axis names the pool
            self.model_names = [str(x) for x in c["model"]]
            key = "train_label" if dataset == "harness_truthfulqa_mc_0" else "train_score"
            # (prompts, n)
            Ytr, Yte = np.asarray(c["data"][key], np.int8), np.asarray(c["data"]["test_score"], np.int8)
            Ptr, Pte = list(d["prompt"]["train_prompt"]), list(d["prompt"]["test_prompt"])
            ftr, fte, names = self._families(dataset, Ptr, Pte, d["embedding"], int(K), families)
            self._Etr = np.asarray(d["embedding"]["train_embed"], np.float32)
            self._Ete = np.asarray(d["embedding"]["test_embed"], np.float32)
        if shuffle:
            # per-seed agent order: pools are stored weak -> strong, so lowest-index tie-breaks were not random
            perm = np.random.default_rng(stable_seed_32(seed, "agent_order")).permutation(Ytr.shape[1])
            Ytr, Yte, self.model_names = Ytr[:, perm], Yte[:, perm], [self.model_names[i] for i in perm]
        self.families = names
        self.K = len(names)
        self._tr = [np.flatnonzero(ftr == k) for k in range(self.K)]     # train prompt rows per family
        self._te = [np.flatnonzero(fte == k) for k in range(self.K)]     # test prompt rows per family
        self._Ytr, self._Yte, self._Ptr, self._Pte = Ytr, Yte, Ptr, Pte
        self._S = np.stack([Ytr[r].mean(0) for r in self._tr], 1).astype(np.float32)   # (n, K)

    @staticmethod
    def _leaderboard(K, families=None):
        """The K largest MMLU subjects of RouterEval's leaderboard_old (5,000 LLMs, per-prompt binary correctness);
        a fixed 80/20 train/test split per subject (rng 0). No embeddings are handed out here: routers embed the text
        themselves. `families: kmeans`: all 57 subjects, K clusters of RouterEval's RoBERTa vectors of the prompts
        (leaderboard_embed, 768-d; read only to infer the families)."""
        base = os.path.dirname(DATA)
        d = pickle.load(open(f"{base}/leaderboard_score/leaderboard_old.pkl", "rb"))["data"]
        P = pickle.load(open(f"{base}/leaderboard_prompt/leaderboard_old_prompt.pkl", "rb"))
        subj = sorted([k for k in d if k.startswith("harness_hendrycksTest_")],
                      key=lambda k: -d[k]["correctness"].shape[0])[:None if families else K]
        if families:
            E = pickle.load(open(f"{base}/leaderboard_embed/leaderboard_old_embed/RoBERTa_result.pkl", "rb"))
            Etr, Ete = [], []
        rng = np.random.default_rng(0)
        Ytr, Yte, Ptr, Pte, ftr, fte = [], [], [], [], [], []
        for i, k in enumerate(subj):
            Y = np.asarray(d[k]["correctness"], np.int8)
            perm = rng.permutation(len(Y))
            cut = int(0.8 * len(Y))
            Ytr.append(Y[perm[:cut]])
            Yte.append(Y[perm[cut:]])
            prompts = list(P[k])
            Ptr += [prompts[j] for j in perm[:cut]]
            Pte += [prompts[j] for j in perm[cut:]]
            ftr += [i] * cut
            fte += [i] * (len(Y) - cut)
            if families:
                Etr.append(E[k][perm[:cut]])
                Ete.append(E[k][perm[cut:]])
        names = [k.replace("harness_hendrycksTest_", "").replace("_5", "").replace("_", " ") for k in subj]
        ftr, fte = np.array(ftr), np.array(fte)
        if families:
            ftr, fte, names = _kmeans(np.concatenate(Etr), np.concatenate(Ete), K)
        return np.concatenate(Ytr), np.concatenate(Yte), Ptr, Pte, ftr, fte, names, None, None

    @staticmethod
    def _families(dataset, Ptr, Pte, emb, K, families=None):
        """K largest MMLU subjects (from the prompt text) or K KMeans clusters of their embeddings; returns train/test
        family ids and names."""
        s_tr = [(SUBJECT.search(str(p)) or [None, None])[1] for p in Ptr]
        if dataset == "mmlu" and all(s_tr) and not families:
            s_te = [(SUBJECT.search(str(p)) or [None, "?"])[1] for p in Pte]
            # name breaks count ties (set order varies with PYTHONHASHSEED)
            top = [s for s, _ in sorted(((s, s_tr.count(s)) for s in set(s_tr)), key=lambda x: (-x[1], x[0]))[:K]]
            idx = {s: i for i, s in enumerate(top)}
            return (np.array([idx.get(s, -1) for s in s_tr]), np.array([idx.get(s, -1) for s in s_te]), top)
        return _kmeans(emb["train_embed"], emb["test_embed"], K)

    # ---- churn: a pool is fixed; replaced agents keep their real model (a swap would change the pool)
    def snapshot(self):
        return None
    def restore(self, snap):
        pass
    def redraw(self, ids, rng):
        pass

    def true_skill(self) -> np.ndarray:
        return self._S
    def declared(self, source: str = "programmatic") -> np.ndarray:
        return declared_for(self._S, self.seed, source)

    def text(self, f: int, inst: int, probe: bool = False) -> str:
        """Probe instances (index-seeded) address the family's TRAIN prompts, task instances its TEST prompts."""
        rows, P = (self._tr, self._Ptr) if probe else (self._te, self._Pte)
        return str(P[rows[f][inst % len(rows[f])]])

    def embedding(self, f: int, inst: int, probe: bool = False) -> np.ndarray:
        """Their RoBERTa embedding of the same prompt `text` returns (unit-normalised)."""
        rows, E = (self._tr, self._Etr) if probe else (self._te, self._Ete)
        if E is None:  # leaderboard pool: no per-prompt embeddings shipped
            return None
        e = E[rows[f][inst % len(rows[f])]]
        return e / (np.linalg.norm(e) + 1e-9)

    def task_pool_sizes(self) -> np.ndarray:
        return np.array([len(r) for r in self._te])

    def execute(self, a: int, task) -> int:
        r = self._te[task.family]
        return int(self._Yte[r[task.instance % len(r)], a])

    def execute_many(self, agents, families, inst) -> np.ndarray:
        """Probes (from World._probe) carry index-seeded instances: mapped onto TRAIN rows of the family."""
        agents, families, inst = np.broadcast_arrays(np.asarray(agents), np.asarray(families), np.asarray(inst))
        out = np.empty(agents.shape, np.int8)
        for f in np.unique(families):
            m = families == f
            r = self._tr[f]
            out[m] = self._Ytr[r[inst[m] % len(r)], agents[m]]
        return out

    def stats(self) -> dict:
        return {"routereval_K": self.K, "routereval_families": self.families[:8],
                "routereval_test_prompts": int(sum(len(r) for r in self._te))}
