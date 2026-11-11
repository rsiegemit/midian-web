"""LinUCB-honest: a contextual bandit whose only context is the agent's own observed outcome history.

Mechanism: per family f the context of agent a is x = [1, mean_af, sqrt(count_af), mean_a over families] -- never model
identity, specialty or the declared channel. A ridge model per family (A_f = I + sum x x^T, b_f = sum x y) scores arms
by x^T theta_f + alpha * sqrt(x^T A_f^-1 x). The b warm-up pulls per arm train the model; observe updates it online.
bonus="own" (a post-hoc variant, see docs/errata.md) computes the exploration bonus from the agent's own evidence
[1, sqrt(count)] only; the default "context" is the pre-registered form.

Ledger: build = n*K*b probes; fetch = n comparisons; observe = 0.
Params: alpha=1.0, bonus="context"."""
import numpy as np

from ._est import probe_means, running_mean
from .base import Method


class LinUcbHonest(Method):
    name = "linucb_honest"
    needs = frozenset({"probe"})

    def __init__(self, alpha=1.0, bonus="context", **p):
        # bonus="own" (post-hoc variant, docs/errata.md): the exploration bonus uses only the agent's OWN evidence for
        # the family ([1, sqrt(count)]), not the full context. With the full context, agents tied at the top estimate
        # are separated by how ATYPICAL their cross-family mean is -- i.e. weak agents that got lucky -- so LinUCB fell
        # to random at 10^4-10^5. Default "context" keeps the pre-registered behaviour (and every existing row).
        super().__init__(alpha=alpha, **({"bonus": bonus} if bonus != "context" else {}), **p)
        if bonus not in ("context", "own"):
            raise ValueError(f"unknown bonus {bonus!r}")
        self.alpha, self.bonus = float(alpha), bonus

    def features(self, f):
        """Context of every agent for family f: a function of observed outcomes only. float64[n, 4]."""
        c = self.cnt[:, f]
        return np.stack([np.ones(self.view.n), self.mean[:, f], np.sqrt(c), self.mean.mean(1)], 1)

    def build(self, view, budget):
        self.view, d = view, 4
        self.cnt = np.full((view.n, view.K), budget.b, np.int64)
        self.mean = probe_means(view, budget.b)
        self.A = np.tile(np.eye(d), (view.K, 1, 1))
        self.b = np.zeros((view.K, d))
        for f in range(view.K):                                  # the warm-up pulls train the model, one row per arm
            x = self.features(f)
            self.A[f] += budget.b * x.T @ x
            self.b[f] += budget.b * x.T @ self.mean[:, f]

    def fetch(self, task):
        f = task.family
        x = self.features(f)
        Ainv = np.linalg.inv(self.A[f])
        self.view.ledger.compare(self.view.n)
        if self.bonus == "own":
            # uncertainty of the agent's own (intercept, count) evidence
            xo = x[:, [0, 2]]
            Ao = np.linalg.inv(self.A[f][np.ix_([0, 2], [0, 2])])
            bonus = np.sqrt(np.einsum("ij,jk,ik->i", xo, Ao, xo)) / np.sqrt(self.cnt[:, f])
        else:
            bonus = np.sqrt(np.einsum("ij,jk,ik->i", x, Ainv, x))
        return int(np.argmax(x @ (Ainv @ self.b[f]) + self.alpha * bonus))

    def observe(self, task, agent, outcome):
        f = task.family
        x = self.features(f)[agent]
        self.A[f] += np.outer(x, x)
        self.b[f] += x * outcome
        running_mean(self.mean, self.cnt, agent, f, outcome)
