"""Per-family fixed-budget best-arm identification (sequential halving) over all agents.

Mechanism: per family, ceil(log2 n) rounds on a budget of n*b probes: probe the surviving agents equally, keep the
better half. With peer_reported=True the router is not a trusted observer: each probe outcome reaches it only as the
reports of r-1 random other agents, aggregated by a per-reporter trimmed mean (MIDIAN's channel). Fetch is a cached
lookup. audit (peer_reported only, 2026-10-07 review ablation: halving + MIDIAN's audits, no tree): a uniform `audit`
rate (True = 5%, MIDIAN's) of probe instances is re-run by the auditor (`view.probe_at`, charged as a probe) and every
peer's report about it compared with the truth; a reporter with STRIKES mismatches is excluded from every later
aggregation (MIDIAN's rule). The tournament then gets (1 - rate) of the budget, so audits stay inside n*K*b.

Ledger: build <= n*K*b probes (+ r-1 reports per probe when peer_reported); fetch = 1 comparison; observe = 0.
Churn: churn_mode="rebuild" reruns the whole build (charged); "stale" keeps the old picks.
Params: peer_reported=False, r=10, delta=1/3, churn_mode="stale", audit=False."""
import math

import numpy as np

from ._est import CHUNK, audit_rate, audit_reports, lookup, trimmed_by_reporter
from .base import Method


def halving(view, f, budget, peers=0, delta=1 / 3, rate=0.0, hits=None, excluded=None, ranked=False):
    """Sequential halving over all agents (a random subset when budget < n) for family f. Returns (best agent, probes
    used, ranking): ranked=True (team waves) ranks every agent by rounds survived, then mean outcome, else None.
    peers>0: the router is NOT a trusted observer — each probe outcome reaches it only as the reports of `peers`
    random other agents (liars may corrupt them), aggregated by a per-reporter trimmed mean, exactly the channel of
    MIDIAN w/o audits. `rate` > 0 (peers>0 only): MIDIAN's report audits (strikes in `hits`, exclusions in
    `excluded`, both shared across families); excluded reporters are masked before trimming."""
    n = view.n
    tot, cnt, used, audits = np.zeros(n), np.zeros(n, np.int64), 0, 0
    # budget < n (b=1 with audits): one probe each for a random subset, sized so its audits still fit. Post-hoc,
    # 2026-11-16: before, round 0 could not afford one pull per agent, no probe was made, every family got agent 0.
    alive = (np.arange(n) if budget >= n
             else np.sort(view.rng.choice(n, max(1, int(budget * (1 - rate))), replace=False)))
    rounds = max(1, math.ceil(math.log2(alive.size)))
    stage = np.zeros(n, np.int32)                                       # rounds survived
    for r in range(rounds):
        pulls = max(1, (budget - used) // (alive.size * (rounds - r)))
        if alive.size == 1 or pulls * alive.size > budget - used:
            break
        for lo in range(0, alive.size, CHUNK):
            a = alive[lo:lo + CHUNK]
            k0 = view.probe_index(a, f)                  # not cnt[a]: a churn rebuild continues the stayers' indices
            out = view.probe_many(a, f, pulls)
            if peers:
                # random peers, never self
                rep = (a[:, None] + view.rng.integers(1, n, (a.size, peers))) % n
                reported = view.report_many(rep[:, :, None], a[:, None, None], out[:, None, :], f)
                if rate:
                    audits += audit_reports(view, rate, hits, excluded, a, np.full(a.size, f), k0, rep, reported)
                out = trimmed_by_reporter(reported, delta, peers + 1, excluded[rep] if rate else None)[:, None] * pulls
            tot[a] += out.sum(1)
            cnt[a] += pulls
        used += alive.size * pulls
        alive = alive[np.argsort(-tot[alive] / cnt[alive], kind="stable")[:max(1, alive.size // 2)]]
        stage[alive] += 1
    order = np.lexsort((-tot / np.maximum(cnt, 1), -stage)) if ranked else None
    return int(alive[np.argmax(tot[alive] / np.maximum(cnt[alive], 1))]), used + audits, order


class SequentialHalving(Method):
    name = "sequential_halving"
    needs = frozenset({"probe"})

    def __init__(self, peer_reported=False, r=10, delta=1 / 3, churn_mode="stale", audit=False, **p):
        super().__init__(peer_reported=peer_reported, r=r, delta=delta, churn_mode=churn_mode, audit=audit, **p)
        if churn_mode not in ("stale", "rebuild"):
            raise ValueError(f"unknown churn_mode {churn_mode!r}")
        self.peers, self.delta, self.churn_mode = (r - 1) if peer_reported else 0, delta, churn_mode
        self.rate = audit_rate(audit)
        if self.rate and not peer_reported:
            raise ValueError("audit needs peer_reported=True (a trusted observer has no reports to audit)")
        if peer_reported:
            self.needs = self.needs | {"reports"}                       # no trusted observer: MIDIAN's channel

    def build(self, view, budget):
        self.view, self.budget = view, budget
        hits, excluded = np.zeros(view.n, np.int32), np.zeros(view.n, bool)
        per_f = int(view.n * budget.b * (1 - self.rate))                  # audits are paid from the same budget
        res = [halving(view, f, per_f, self.peers, self.delta, self.rate, hits, excluded, view.busy is not None)
               for f in range(view.K)]
        self.stats = {"excluded": int(excluded.sum())} if self.rate else {}
        self.excluded = excluded if self.rate else None                # the runner counts them by truth
        self.best, self.order = np.array([a for a, _, _ in res]), [o for _, _, o in res]
        assert sum(u for _, u, _ in res) <= budget.total_probes(view.n, view.K)

    def fetch(self, task):
        busy, f = self.view.busy, task.family
        if busy is None or not busy[self.best[f]]:
            return lookup(self.view, self.best, f)
        i = int(np.argmax(~busy[self.order[f]]))                          # team waves: the next-ranked free agent
        self.view.ledger.compare(i + 1)
        return int(self.order[f][i])

    def churn(self, departed, arrived):
        """rebuild: the full n*K*b halving again at every churn event (charged); stale: keep the old picks."""
        if self.churn_mode == "rebuild":
            self.build(self.view, self.budget)
