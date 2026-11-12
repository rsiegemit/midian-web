"""The key control: MIDIAN's probes without the tree or the report channel.

Mechanism: est = mean of b probes per (agent, family); fetch takes argmax_a est[a, f]; online=True folds every routed
outcome into a running mean.
index="heap" (2026-11-11 review baseline: a flat router that caches each family's best agent and keeps the ranking in
a heap / balanced tree instead of rescanning all n per request): the same estimates and picks, only the routing cost
differs. It charges what a per-family tournament (winner) tree over the n agents costs: the root holds the family's
best, so fetch = 1 comparison (a cached `lookup`); an update of est[a, f] replays a's leaf-to-root path, one comparison
per level = ceil(log2 n) comparisons (charged in full even where a leaf sits one level higher; a binary heap's sift-up
costs at most as much, its sift-down up to twice). The pick is computed by np.argmax over est[:, f] after each update,
which is what that tree's root holds (ties to the lowest id). The tree's build is not charged, as MIDIAN's is not.

Ledger: build = n*K*b probes; fetch = n comparisons (index="heap": 1); observe = 0 (index="heap", online:
ceil(log2 n) comparisons).
Churn: |arrived|*K*b probes (the replaced agents are re-probed); index="heap" adds |arrived|*K*ceil(log2 n)
comparisons (one tree update per re-probed estimate).
Params: online=False, index="scan" (as published; stored only when not "scan")."""
import numpy as np

from ._est import lookup, probe_means, reprobe, running_mean, scan_argmax
from .base import Method


class FlatProbeArgmax(Method):
    name = "flat_probe_argmax"
    needs = frozenset({"probe"})

    def __init__(self, online=False, index="scan", **p):
        super().__init__(online=online, **({"index": index} if index != "scan" else {}), **p)
        if index not in ("scan", "heap"):
            raise ValueError(f"unknown index {index!r}")
        self.online, self.heap = online, index == "heap"

    def build(self, view, budget):
        self.view, self.b = view, budget.b
        self.cnt = np.full((view.n, view.K), budget.b, np.int64)
        self.est = probe_means(view, budget.b)
        if self.heap:                            # each family's root; a tree update = ceil(log2 n) comparisons
            self.best, self.depth = self.est.argmax(0), (view.n - 1).bit_length()

    def fetch(self, task):
        if self.heap:
            return lookup(self.view, self.best, task.family)
        return scan_argmax(self.view, self.est[:, task.family])

    def observe(self, task, agent, outcome):
        if self.online:
            running_mean(self.est, self.cnt, agent, task.family, outcome)
            if self.heap:
                self.view.ledger.compare(self.depth)
                self.best[task.family] = np.argmax(self.est[:, task.family])

    def churn(self, departed, arrived):
        """Re-probe the replaced agents b times per family (len(arrived)*K*b probes)."""
        ids = np.asarray(arrived)
        self.est[ids] = reprobe(self.view, ids, self.b).mean(-1)
        self.cnt[ids] = self.b
        if self.heap:
            self.view.ledger.compare(len(ids) * self.view.K * self.depth)
            self.best = self.est.argmax(0)
