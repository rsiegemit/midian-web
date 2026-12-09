"""Shared estimation helpers. Every probing method spends the same build budget through here."""
from __future__ import annotations

import numpy as np

from .base import Method

CHUNK = 1_000_000


def probe_successes(view, b: int) -> np.ndarray:
    """Probe every agent b times per family (n*K*b probes, chunked). Returns successes float64[n, K]."""
    S = np.zeros((view.n, view.K))                 # float: exact-estimate mocks return fractions
    for f in range(view.K):
        for lo in range(0, view.n, CHUNK):
            hi = min(view.n, lo + CHUNK)
            S[lo:hi, f] = view.probe_many(np.arange(lo, hi), f, b).sum(1)
    return S


def probe_means(view, b: int) -> np.ndarray:
    """Mean of b probes per (agent, family), float64[n, K] (the division happens in float64, before any cast)."""
    return probe_successes(view, b) / b


def reprobe(view, ids, b: int) -> np.ndarray:
    """Churn repair: probe agents `ids` b times on every family; outcomes[len(ids), K, b]."""
    return view.probe_many(np.asarray(ids)[:, None], np.arange(view.K)[None, :], b)


def running_mean(est, cnt, a, f, outcome) -> None:
    """Online update of one (agent, family) estimate: count += 1, then est += (outcome - est) / count."""
    cnt[a, f] += 1
    est[a, f] += (outcome - est[a, f]) / cnt[a, f]


def scan_argmax(view, values) -> int:
    """Argmax over all n agents, charged as an O(n) comparison scan; agents on the current team (view.busy) skipped."""
    view.ledger.compare(view.n)
    return int(np.argmax(values if view.busy is None else np.where(view.busy, -np.inf, values)))


def lookup(view, best, f) -> int:
    """A precomputed per-family pick, charged as one comparison."""
    view.ledger.compare(1)
    return int(best[f])


def others(s: int) -> np.ndarray:
    """int32[s, s-1]: row m lists the positions 0..s-1 other than m (a member's peers within a group of s)."""
    return np.array([[j for j in range(s) if j != m] for m in range(s)], np.int32)


def cohort_blocks(cohorts: np.ndarray, step: int) -> list:
    """Full cohorts in blocks of `step`, then the short last cohort (its -1 padding dropped) as a block of its own."""
    short = cohorts[-1, -1] < 0
    full = cohorts[:len(cohorts) - short]
    blocks = [full[lo:lo + step] for lo in range(0, len(full), step)]
    if short:
        blocks.append(cohorts[-1][cohorts[-1] >= 0][None, :])
    return blocks


class BetaBandit(Method):
    """Thompson sampling over Beta(alpha, beta) per (agent, family); subclasses set the prior in `prior(view)`."""
    needs = frozenset({"probe"})

    def prior(self, view):                       # -> (alpha0, beta0) arrays or scalars
        return 1.0, 1.0

    def build(self, view, budget):
        self.view = view
        a0, b0 = self.prior(view)
        s = probe_successes(view, budget.b)
        self.alpha, self.beta = a0 + s, b0 + (budget.b - s)

    def fetch(self, task):
        return scan_argmax(self.view, self.view.rng.beta(self.alpha[:, task.family], self.beta[:, task.family]))

    def observe(self, task, agent, outcome):
        (self.alpha if outcome else self.beta)[agent, task.family] += 1


REPORT_ELEMS = 8_000_000       # cap on one report tensor: n*K*b*(r-1) is never materialized at once
AUDIT_RATE = 0.05              # audit=True
STRIKES = 2                    # mismatches before a reporter is excluded


def _trim(delta: float, s: int) -> int:
    """floor(delta*(s-1)): what a cohort of size s trims from each side."""
    return int(delta * (s - 1) + 1e-9)


def trim_k(delta: float, s: int, b: int) -> int:
    """Reports trimmed from each side for a cohort of size s, clamped to leave one report."""
    return max(0, min(_trim(delta, s), ((s - 1) * b - 1) // 2))


def trimmed_mean(x: np.ndarray, t: int) -> np.ndarray:
    """Trimmed mean along the last axis: sort, drop t from each end, average."""
    x = np.sort(x, axis=-1)
    return x[..., t:x.shape[-1] - t].mean(-1)


def trimmed_by_reporter(rep: np.ndarray, delta: float, s: int, exclude: np.ndarray | None = None):
    """rep[..., s-1, b] -> mean after dropping the floor(delta*(s-1)) highest- and lowest-reporting PEERS
    (a colluding peer corrupts all b of its reports at once, so trimming reports one by one under-trims).
    `exclude[..., s-1]` (bool) drops reporters before trimming (MIDIAN's audits), unless it excludes every reporter of
    a member (then all count); the trim then adapts to how many remain."""
    per = rep.mean(-1)
    if exclude is None:
        return trimmed_mean(per, min(_trim(delta, s), (s - 2) // 2))
    exclude = exclude & ~exclude.all(-1, keepdims=True)
    per = np.sort(np.where(exclude, np.nan, per), axis=-1)                       # NaN sorts last
    v = (~exclude).sum(-1, keepdims=True)
    t = np.clip(np.minimum(_trim(delta, s), (v - 2) // 2), 0, None)
    cs = np.cumsum(np.nan_to_num(per), -1)
    hi = np.maximum(v - t, 1)
    tot = np.take_along_axis(cs, hi - 1, -1) - np.where(t > 0, np.take_along_axis(cs, np.maximum(t - 1, 0), -1), 0)
    return (tot / np.maximum(hi - t, 1))[..., 0]


def peer_estimate(view, agents, fams, reps: int, reporters: np.ndarray, delta: float, exclude=None):
    """Probe agents[i] on fams[i] `reps` times; each of reporters[i, :] reports EVERY outcome (one report per probe);
    trimmed per-reporter mean. Charges V*reps probes and V*k*reps reports. Returns (est[V], reports[V, k, reps])."""
    agents, fams = np.broadcast_arrays(np.asarray(agents), np.asarray(fams))
    out = view.probe_many(agents, fams, reps)                                                 # (V, reps)
    per = view.report_many(reporters[:, :, None], agents[:, None, None], out[:, None, :],     # (V, k, reps)
                           fams[:, None, None])
    return trimmed_by_reporter(per, delta, per.shape[1] + 1, exclude), per


def audit_rate(audit) -> float:
    """The `audit` param as a rate: True = AUDIT_RATE, False/0 = off, a number = that rate."""
    return (AUDIT_RATE if audit is True else float(audit)) if audit else 0.0


def strike(hits, excluded, reporters, claims, truth) -> np.ndarray:
    """Count claim != truth per reporter in hits; exclude (in place) at STRIKES mismatches; return the ids newly
    excluded."""
    np.add.at(hits, reporters[claims != truth], 1)
    new = (hits >= STRIKES) & ~excluded
    excluded |= new
    return np.flatnonzero(new)


def audit_reports(view, rate, hits, excluded, agents, fams, k0, reporters, claims) -> int:
    """MIDIAN's report audit: re-run a uniform `rate` of the (probe v, pull j) instances (`view.probe_at`: the same
    index-seeded instance agents[v], fams[v], k0[v] + j, charged as a probe) and strike every reporter whose
    claims[v, :, j] differs from the truth (reporters[V, peers], claims[V, peers, pulls]). Returns the instances
    audited."""
    v, j = np.nonzero(view.rng.random(claims[:, 0].shape) < rate)
    if v.size:
        truth = view.probe_at(agents[v], fams[v], k0[v] + j)
        strike(hits, excluded, reporters[v], claims[v, :, j], truth[:, None])
    return v.size


def probe_outcomes(view, b: int) -> np.ndarray:
    """Every agent b times per family: outcomes[n, K, b] (n*K*b probes, chunked)."""
    out = np.empty((view.n, view.K, b), np.float32)
    for lo in range(0, view.n, CHUNK):
        agents = np.arange(lo, min(view.n, lo + CHUNK))
        out[lo:lo + CHUNK] = view.probe_many(agents[:, None], np.arange(view.K)[None, :], b)
    return out


def FAM5(K):
    """The family axis of a (C, s, K, reporter, b) report block."""
    return np.arange(K).reshape(1, 1, K, 1, 1)


def peer_reported_estimates(view, b: int, cohorts: np.ndarray, delta: float, by_reporter: bool = False,
                            outcomes: np.ndarray | None = None) -> np.ndarray:
    """MIDIAN's level-0 estimates: b probes per (agent, family), each outcome reported by
    every other member of the agent's cohort, aggregated by a trimmed mean. `cohorts` is int32[N, r]
    of agent ids with -1 padding, which (padding being contiguous) can only shorten the last cohort.
    Spends exactly n*K*b probes and sum_c size_c*(size_c-1)*K*b reports, in cohort-sized chunks.
    `by_reporter`: trim by peer (each peer's b reports averaged first) instead of report by report.
    `outcomes[n, K, b]`: already-spent probes (stratified cohorts probe before grouping); reports are still charged."""
    K, r = view.K, cohorts.shape[1]
    est = np.zeros((view.n, K), np.float32)
    step = max(1, min(CHUNK, REPORT_ELEMS // (K * b * max(r - 1, 1))) // r)
    for ag in cohort_blocks(cohorts, step):
        C, s = ag.shape
        if outcomes is not None:
            out = outcomes[ag.ravel()]                                                   # (C*s, K, b)
        else:
            out = view.probe_many(ag.reshape(-1, 1), np.arange(K)[None, :], b)
        if s == 1:                                                                       # no peers to report
            est[ag.ravel()] = out.mean(2)
            continue
        peers = others(s)                                                                # (s, s-1)
        rep = view.report_many(ag[:, peers][:, :, None, :, None],                        # reporter j
                               ag[:, :, None, None, None],                               # about member m
                               out.reshape(C, s, K, 1, b),                               # what j saw
                               FAM5(K)                                                   # about family f
                               ).reshape(C * s, K, s - 1, b)
        est[ag.ravel()] = (trimmed_by_reporter(rep, delta, s) if by_reporter            # trim by peer
                           else trimmed_mean(rep.reshape(C * s, K, -1), trim_k(delta, s, b)))  # trim single reports
    return est

def observed_reports(view, f: int, b: int, observers):
    """Decentralized estimation: probe every agent b times on family f; each outcome is reported by ONE peer chosen by
    `observers(agents, b) -> int[m, b]`. Yields (agents, reporters, reported) per chunk. n*b probes and n*b reports."""
    for lo in range(0, view.n, CHUNK):
        ag = np.arange(lo, min(view.n, lo + CHUNK))
        obs = observers(ag, b)
        yield ag, obs, view.report_many(obs, ag[:, None], view.probe_many(ag, f, b), f)


def greedy_walk(view, start: int, depth: int, neighbors, score) -> int:
    """Greedy search on a graph: at each hop ask the current node's neighbours (2 messages each), move to the
    best-scoring one; return the best-scoring agent seen. `neighbors(cur) -> ids`, `score(cur, ids) -> values`."""
    cur, best = start, (-np.inf, start)
    for _ in range(depth):
        nb = neighbors(cur)
        sc = score(cur, nb)
        view.bus.send_many(2 * len(nb))
        view.ledger.compare(len(nb))
        view.ledger.hop(1)
        i = int(np.argmax(sc))
        best = max(best, (float(sc[i]), int(nb[i])))
        cur = int(nb[i])
    return best[1]
