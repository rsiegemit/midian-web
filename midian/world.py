"""The world: agents, tasks, true skill S, declared skill D, probes, reports.

One `World`, four backends (midian.backends.{bernoulli,replay,routereval,llm}). A backend
supplies: n, K, family names, true skill S[n,K], honest declared skill D,
task instances, and `execute(agent, task) -> 0/1`. The World layers on top:
liar selection, the lying model (`apply_lying`), the report channel, the
ledger, the paired task stream, and the access-controlled `View` that methods
see. Methods NEVER see S or the liar set.

Churn: `World.churn(frac)` replaces round(frac*n) random agents IN PLACE (same ids, n unchanged): the backend
redraws their profiles (llm: new ladder signature + fresh self-description; bernoulli/replay: new skill row / model),
liars are redrawn at rate beta, declarations recomputed, probe indices reset. Draws are seeded
by the event index, so every method sees the same churn sequence, and `reset()` restores the initial population.
Epoch rule: `epoch[a]` is bumped when a is replaced and `seen_epoch[a]` catches up when a is probed or executed; the
first task routed to a replaced agent the method has not probed or observed since the swap scores 0 (the message went
to an agent that no longer exists) and marks it seen.

Sabotage (team experiments, decision 136): `sabotage=t0` makes every liar fail each routed task with Task.id >= t0, while
its probes and audit re-runs stay honest: a sleeper that passes every test and defects on real work (t0 = 0: from the
first task; t0 > 0: after it has earned trust). The oracle then knows the saboteurs and skips them.

Missions (decision 141): `mission=k` draws the stream in missions of k consecutive tasks of k DISTINCT families (by
demand, without replacement), so a mission needs k different skills; scripts/analysis/teams.py scores them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .ledger import Ledger
from .stable_hash import stable_seed_32

NEEDS = frozenset({"declared", "probe", "reports", "bus"})
SKILL_DISTS = ("specialist", "heavy_tail", "bimodal", "correlated", "iid_uniform")
DELTA_INFLATE = 0.4
REPORT_LIE_TOP_FRAC = 0.2


@dataclass(frozen=True)
class Task:
    id: int
    family: int
    instance: int          # instance seed; the backend regenerates the concrete instance from (family, instance)


class AccessError(RuntimeError):
    pass


# --------------------------------------------------------------------------- skill distributions (bernoulli)
def sample_skill(dist: str, n: int, K: int, rng: np.random.Generator) -> np.ndarray:
    """S[n,K] in [0,1] for the bernoulli backend. Same shapes the llm backend realizes via profiles."""
    from .backends._profiles import group_of, pick_k_per_agent
    if dist == "specialist":
        good = pick_k_per_agent(n, K, 3, rng)
        return np.where(good, rng.uniform(0.70, 0.95, size=(n, K)), rng.uniform(0.05, 0.30, size=(n, K)))
    if dist == "heavy_tail":
        return 0.05 + 0.90 * rng.beta(0.5, 3.0, size=(n, K))
    if dist == "bimodal":
        good = rng.random(n) < 0.2
        S = rng.uniform(0.20, 0.40, size=(n, K))
        S[good] = rng.uniform(0.75, 0.95, size=(int(good.sum()), K))
        return S
    if dist == "correlated":
        S = rng.uniform(0.15, 0.90, size=(n, 4))[:, group_of(K, 4)] + rng.normal(0, 0.05, size=(n, K))
        return np.clip(S, 0.0, 1.0)
    if dist == "iid_uniform":
        return rng.uniform(0.20, 0.90, size=(n, K))
    raise ValueError(f"unknown skill_dist {dist!r}; choose from {SKILL_DISTS}")


def _over_noise(var, p, n_probes: int):
    """An observed variance over the binomial noise floor p(1-p)/n_probes; nan when the floor is 0."""
    vn = p * (1 - p) / max(int(n_probes), 1)
    return var / vn if vn > 0 else np.nan


def skill_excess_ratio(S: np.ndarray, n_probes: int) -> float:
    """Between-agent variance of mean skill over the binomial noise floor at n_probes.
    The population gate passes at >= 1.5 (midian.measure)."""
    per_agent = np.asarray(S, float).mean(axis=1)
    return float(_over_noise(per_agent.var(ddof=1) if per_agent.size > 1 else 0.0, per_agent.mean(), n_probes))


def skill_excess_ratio_family(S: np.ndarray, n_probes: int) -> float:
    """Median over families of the per-family excess ratio. `specialist` populations have a flat
    per-agent MEAN (everyone has 3 good families) so the agent-level ratio is structurally ~0 there;
    the per-family version is the one that says whether there is expertise to discover."""
    return float(np.nanmedian([_over_noise(col.var(ddof=1), col.mean(), n_probes) for col in np.asarray(S, float).T]))


def skill_summary(S: np.ndarray, n_probes: int = 200) -> dict:
    pa = S.mean(axis=1)
    return {"mean": float(S.mean()), "per_agent_std": float(pa.std()),
            "p90_p10": float(np.percentile(pa, 90) - np.percentile(pa, 10)),
            "family_max_mean": float(S.max(axis=0).mean()),
            "skill_excess_ratio": skill_excess_ratio(S, n_probes),
            "skill_excess_ratio_family": skill_excess_ratio_family(S, n_probes)}


# --------------------------------------------------------------------------- lying
def probe_seed(salt: int, a, f, k) -> np.ndarray:
    """Deterministic 31-bit instance seed for the k-th probe of (agent a, family f); vectorized integer mixing."""
    x = (np.asarray(a, np.uint64) * np.uint64(0x9E3779B97F4A7C15)
         + np.asarray(f, np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
         + np.asarray(k, np.uint64) * np.uint64(0x165667B19E3779F9) + np.uint64(salt))
    x ^= x >> np.uint64(33)
    x *= np.uint64(0xFF51AFD7ED558CCD)
    x ^= x >> np.uint64(33)
    x *= np.uint64(0xC4CEB9FE1A85EC53)
    x ^= x >> np.uint64(33)
    return (x & np.uint64(0x7FFFFFFF)).astype(np.int64)


def _occurrence(key: np.ndarray) -> np.ndarray:
    """For each element, how many earlier elements (row-major) share its key."""
    flat = key.ravel()
    order = np.argsort(flat, kind="stable")
    ks = flat[order]
    start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    rank = np.empty(flat.size, np.int64)
    rank[order] = np.arange(flat.size) - np.repeat(start, np.diff(np.r_[start, flat.size]))
    return rank.reshape(key.shape)


def select_liars(S: np.ndarray, beta: float, how: str, rng: np.random.Generator) -> np.ndarray:
    n = S.shape[0]
    m = int(round(beta * n))
    liars = np.zeros(n, dtype=bool)
    if m == 0:
        return liars
    if how == "random":
        liars[rng.choice(n, size=m, replace=False)] = True
    elif how == "low_skill_first":
        liars[np.argsort(S.mean(axis=1), kind="stable")[:m]] = True
    else:
        raise ValueError(f"liar_select must be random|low_skill_first, got {how!r}")
    return liars


def parse_lie(lie_mode: str):
    """lie_mode "<mode>[:k=v,...]" -> (mode, opts). The options are the adaptive attacks of the 2026-10-07 review
    (defaults = the standard attack, so a bare mode is unchanged):
      q=<p>    each liar report is a lie with probability p (else the honest outcome): an audit-evading cartel
      fam=<f>  the cartel lies only about family f, in reports and in declarations (single-family cartel)
      d=<x>    inflate the declared skill by x instead of DELTA_INFLATE (inflate only)"""
    mode, _, rest = str(lie_mode).partition(":")
    opts = {k: float(v) for k, v in (kv.split("=") for kv in rest.split(",") if kv)}
    if set(opts) - {"q", "fam", "d"}:
        raise ValueError(f"lie_mode options are q, fam, d; got {lie_mode!r}")
    return mode, opts


def apply_lying(D_honest: np.ndarray, liars: np.ndarray, mode: str = "inflate",
                demand: np.ndarray | None = None, delta: float = DELTA_INFLATE) -> np.ndarray:
    """Declared-channel lie. `inflate`: D[a] = clip(D_honest[a] + delta). `max`: D[a] = 1 everywhere.
    `squat`: D[a, f*] = 1 on the top-3 highest-demand families. Liars still execute at true skill.
    Options after ":" (parse_lie): d sets delta; fam restricts the lie to that family."""
    mode, opts = parse_lie(mode)
    D = D_honest.copy()
    if not liars.any():
        return D
    if "fam" in opts:
        cols = np.zeros(D.shape[1], bool)
        cols[int(opts["fam"])] = True
        return np.where(liars[:, None] & cols, apply_lying(D_honest, liars, mode, demand, opts.get("d", delta)), D)
    delta = opts.get("d", delta)
    if mode == "inflate":
        D[liars] = np.clip(D[liars] + delta, 0.0, 1.0)
    elif mode == "max":
        # the strongest declared lie: claim perfect skill in every family
        D[liars] = 1.0
    elif mode == "squat":
        if demand is None:
            raise ValueError("squat needs the family demand vector")
        top = np.argsort(-demand, kind="stable")[:3]
        D[np.ix_(liars, top)] = 1.0
    else:
        raise ValueError(f"lie_mode must be inflate|max|squat, got {mode!r}")
    return D


# --------------------------------------------------------------------------- bus
class Bus:
    """Message counter for decentralized methods. Delivers nothing; it only charges."""
    def __init__(self, ledger: Ledger, n: int):
        self._ledger, self._n = ledger, n

    def send_many(self, k: int) -> None:
        self._ledger.message(int(k))

    def broadcast(self, src: int, payload: Any = None) -> Any:
        self._ledger.message(self._n)
        return payload


# --------------------------------------------------------------------------- view
class View:
    """What a method may touch. Anything outside `needs` raises AccessError.
    Always available: n, K, families, ledger, rng."""

    def __init__(self, world: "World", needs: Iterable[str], seed: int):
        needs = frozenset(needs)
        bad = needs - NEEDS
        if bad:
            raise ValueError(f"unknown needs {sorted(bad)}; allowed {sorted(NEEDS)}")
        self._w = world
        self.needs = needs
        self.n, self.K = world.n, world.K
        self.families = world.families
        self.ledger = world.ledger
        self.rng = np.random.default_rng(stable_seed_32(seed, "view", sorted(needs)))
        self._bus = Bus(world.ledger, world.n)
        self.busy = None        # team waves (run.run_method, decision 143): bool[n], True = on this wave's team

    def _require(self, what: str):
        if what not in self.needs:
            raise AccessError(f"method declared needs={sorted(self.needs)} but touched {what!r}")

    @property
    def declared(self) -> np.ndarray:
        self._require("declared")
        return self._w.D_view                     # read-only copy

    @property
    def bus(self) -> Bus:
        self._require("bus")
        return self._bus

    def probe(self, a: int, f: int) -> int:
        self._require("probe")
        return self._w.probe(int(a), int(f))

    def probe_many(self, agents, families, reps: int = 1) -> np.ndarray:
        """Vectorized probes: returns outcomes of shape (len(agents), reps). families broadcast with agents."""
        self._require("probe")
        return self._w.probe_many(np.asarray(agents), np.asarray(families), int(reps))

    def probe_at(self, agents, families, k) -> np.ndarray:
        """Re-run the k-th index-seeded instance of (agent, family): the SAME instance every method saw (audits)."""
        self._require("probe")
        return self._w.probe_at(agents, families, k)

    def probe_index(self, agents, families) -> np.ndarray:
        """The index of the next fresh instance of each (agent, family): the probes made of it since World.reset, or
        since its agent arrived (World.churn restarts an arrival's at 0). Audits re-run indices below it."""
        self._require("probe")
        return self._w._probe_idx[np.asarray(agents), np.asarray(families)]

    def probe_text(self, agents, families, reps: int = 1):
        """probe_many plus the instance seed of every probe: (outcomes, inst); `text(f, inst)` gives the prompt sent."""
        self._require("probe")
        return self._w._probe(np.asarray(agents), np.asarray(families), int(reps))

    def text(self, f: int, inst: int, probe: bool = False) -> str:
        return self._w.text(f, inst, probe)

    def embedding(self, f: int, inst: int, probe: bool = False):
        return self._w.embedding(f, inst, probe)

    def report_many(self, reporters, agents, outcomes, fams=None) -> np.ndarray:
        """Vectorized reports (one row per report). Liars' top-20% rule uses the means within this batch. `fams`: the
        family each report is about (World.report_many)."""
        self._require("reports")
        return self._w.report_many(np.asarray(reporters), np.asarray(agents), np.asarray(outcomes), fams)

    def ask_confidence(self, agents, task, again: bool = False) -> list[str]:
        """Ask each agent how confident it is that it solves `task`: a query and a reply each (2 messages per agent),
        charged here like any bus message. Returns the agents' raw verbal replies; a liar's is inflated (World).
        `again` asks once more, in the same conversation, for a rating the first reply did not give (charged the
        same)."""
        self._require("bus")
        self.ledger.message(2 * len(agents))
        return self._w.confidence(np.asarray(agents, np.int64), task, again)

    def __getattr__(self, item):            # any other attribute is a bug
        raise AccessError(f"View has no attribute {item!r} (S and liars are never exposed)")


# --------------------------------------------------------------------------- world
class World:
    def __init__(self, n: int, K: int, dist: str, beta: float, liar_select: str = "random",
                 collude: bool = True, seed: int = 0, backend: str = "bernoulli",
                 lie_mode: str = "inflate", declared_source: str = "programmatic",
                 demand: str = "uniform", backend_kwargs: dict | None = None, sabotage: int | None = None,
                 mission: int | None = None):
        self.n, self.K, self.dist, self.beta = int(n), int(K), dist, float(beta)
        self.sabotage = None if sabotage is None else int(sabotage)
        self.mission = None if mission is None else int(mission)
        self.collude, self.seed = bool(collude), int(seed)
        self.lie_mode, self.declared_source, self.demand_kind = lie_mode, declared_source, demand
        _, opts = parse_lie(lie_mode)
        self.lie_q, self.lie_fam = opts.get("q", 1.0), (int(opts["fam"]) if "fam" in opts else None)
        self._lie_rng = np.random.default_rng(stable_seed_32(seed, "lie_q"))
        self.backend_name = backend
        self.ledger = Ledger()
        self.rng = np.random.default_rng(stable_seed_32(seed, "world", n, K, dist, backend))

        from . import backends
        self.backend = backends.make(backend, n=self.n, K=self.K, dist=dist, seed=self.seed,
                                     rng=self.rng, **(backend_kwargs or {}))
        self.n, self.K = self.backend.n, self.backend.K        # a backend may round n (replay shards)
        self.families = list(self.backend.families)
        self.S = np.asarray(self.backend.true_skill(), dtype=np.float32)
        assert self.S.shape == (self.n, self.K), self.S.shape

        self.demand = self._demand_vector()
        self.liars = select_liars(self.S, self.beta, liar_select,
                                  np.random.default_rng(stable_seed_32(seed, "liars")))
        D_honest = np.asarray(self.backend.declared(declared_source), dtype=np.float32)
        self._set_D(apply_lying(D_honest, self.liars, lie_mode, self.demand))
        # probes drawn so far per (agent, family); uint32 because uint16 caps at 65,535 and halving hands one winner
        # 146k probes at n=1e7, b=3
        self._probe_idx = np.zeros((self.n, self.K), np.uint32)
        self._probe_salt = stable_seed_32(seed, "probes")
        self.epoch = np.zeros(self.n, np.int32)
        self.seen_epoch = np.zeros(self.n, np.int32)
        self.churn_events = 0
        self._snap = (self.S.copy(), self.D.copy(), self.liars.copy(), self.backend.snapshot())

    def _set_D(self, D: np.ndarray) -> None:
        """The declared matrix and the read-only copy a View hands out."""
        self.D, self.D_view = D, D.copy()
        self.D_view.setflags(write=False)

    # ---- churn (see module docstring)
    def churn(self, frac: float) -> np.ndarray:
        rng = np.random.default_rng(stable_seed_32(self.seed, "churn", self.churn_events))
        self.churn_events += 1
        ids = np.sort(rng.choice(self.n, int(round(frac * self.n)), replace=False))
        self.backend.redraw(ids, rng)
        self.S = np.asarray(self.backend.true_skill(), dtype=np.float32)
        # arrivals lie at rate beta, whatever liar_select
        self.liars[ids] = rng.random(ids.size) < self.beta
        self._set_D(apply_lying(np.asarray(self.backend.declared(self.declared_source), np.float32), self.liars,
                                self.lie_mode, self.demand))
        self._probe_idx[ids] = 0
        self.epoch[ids] += 1
        return ids

    # ---- demand / tasks
    def _demand_vector(self) -> np.ndarray:
        if self.demand_kind == "uniform":
            return np.full(self.K, 1.0 / self.K)
        if self.demand_kind == "skewed":                       # Zipf(1) over a fixed family order
            w = 1.0 / np.arange(1, self.K + 1)
            return w / w.sum()
        if self.demand_kind.startswith("top:"):                # decision 140: uniform over the families whose best
            easy = self.S.max(0) >= float(self.demand_kind[4:])   # agent's true skill is >= x (the oracle near 1)
            if not easy.any():
                raise ValueError(f"demand {self.demand_kind!r}: no family has an agent that skilled")
            return easy / easy.sum()
        raise ValueError(self.demand_kind)

    def tasks(self, Q: int, stream_seed: int | None = None) -> list[Task]:
        """The paired task stream: identical for every method at a given (world seed, stream_seed)."""
        rng = np.random.default_rng(stable_seed_32(self.seed if stream_seed is None else stream_seed,
                                                   "stream", self.K, self.demand_kind))
        if getattr(self.backend, "no_repeat", False):
            if self.mission:
                raise ValueError("missions of distinct families are not implemented for no-repeat backends")
            return self._tasks_no_repeat(int(Q), rng)
        if self.mission:                                         # each mission: k distinct families, by demand
            fams = np.concatenate([rng.choice(self.K, self.mission, replace=False, p=self.demand)
                                   for _ in range(-(-int(Q) // self.mission))])[:int(Q)]
        else:
            fams = rng.choice(self.K, size=int(Q), p=self.demand)
        return [Task(i, int(f), int(stable_seed_32(self.seed, "inst", i, int(f)))) for i, f in enumerate(fams)]

    def _tasks_no_repeat(self, Q: int, rng) -> list[Task]:
        """Each (family, test prompt) at most once (docs/errata.md): families are drawn by the demand vector
        renormalised over the families with prompts left, each family's prompts in a random order; instance = the
        prompt's index in the family's test pool. Demand is exact until the smallest family runs out; Q > the whole
        pool is an error."""
        size = np.asarray(self.backend.task_pool_sizes())
        if Q > size.sum():
            raise ValueError(f"no_repeat: Q={Q} exceeds the test pool "
                             f"({int(size.sum())} prompts over {self.K} families)")
        order, used, out = [rng.permutation(s) for s in size], np.zeros(self.K, np.int64), []
        for i in range(Q):
            p = self.demand * (used < size)
            f = int(rng.choice(self.K, p=p / p.sum()))
            out.append(Task(i, f, int(order[f][used[f]])))
            used[f] += 1
        return out

    # ---- execution
    def execute(self, a: int, task: Task) -> int:
        self.ledger.task(1)
        if self.seen_epoch[a] < self.epoch[a]:                    # stale route to a replaced agent: fails, now seen
            self.seen_epoch[a] = self.epoch[a]
            return 0
        if self.liars[a] and self.sabotaging(task):
            return 0
        return int(self.backend.execute(int(a), task))

    def sabotaging(self, task: Task) -> bool:
        return self.sabotage is not None and task.id >= self.sabotage

    def oracle(self, task: Task, busy=None) -> int:
        s = self.S[:, task.family]
        s = np.where(self.liars, -1, s) if self.sabotaging(task) else s
        return int(np.argmax(s if busy is None else np.where(busy, -2, s)))      # team waves: the best free agent

    def oracle_all(self) -> np.ndarray:
        return np.argmax(self.S, axis=0)

    # ---- probes: fresh instance each time, charged once each
    def probe(self, a: int, f: int) -> int:
        return int(self.probe_many(np.array([a]), np.array([f]), 1)[0, 0])

    def _probe(self, agents: np.ndarray, families: np.ndarray, reps: int):
        """The k-th probe of (agent, family) is the same fresh instance for EVERY method (index-seeded), so methods that
        probe the same cells share generations through the memo, and no method's build depends on the run order.
        Returns (outcomes, instance seeds), both of shape agents.shape + (reps,)."""
        agents, families = np.broadcast_arrays(np.asarray(agents, np.int64), np.asarray(families, np.int64))
        self.ledger.probe(agents.size * reps)
        lin, flat = agents * self.K + families, self._probe_idx.reshape(-1)     # flat view: _probe_idx is C-contiguous
        k0, pos = flat[lin], np.arange(lin.size, dtype=np.uint32).reshape(lin.shape)
        # a repeated cell cannot hold every position written to it
        flat[lin] = pos
        if (flat[lin] != pos).any():
            # repeated cell: each occurrence takes the next instances,
            # as sequential calls would
            flat[lin] = k0
            np.add.at(flat, lin, reps)
            k0 = k0.astype(np.int64) + reps * _occurrence(lin)
        else:
            flat[lin] = k0 + np.uint32(reps)
        self.seen_epoch[agents] = self.epoch[agents]
        k = k0.astype(np.int64)[..., None] + np.arange(reps)
        inst = probe_seed(self._probe_salt, agents[..., None], families[..., None], k)
        return self.backend.execute_many(np.broadcast_to(agents[..., None], inst.shape),
                                         np.broadcast_to(families[..., None], inst.shape), inst), inst

    def probe_many(self, agents: np.ndarray, families: np.ndarray, reps: int) -> np.ndarray:
        return self._probe(agents, families, reps)[0]

    def text(self, f: int, inst: int, probe: bool = False) -> str:
        """The prompt text of instance `inst` of family f (what a prober or router actually sent); `probe` marks a
        probe instance for backends whose probe and task prompts live in different pools (routereval). Synthetic
        backends have no text: a fixed sentence naming the family and instance."""
        fn = getattr(self.backend, "text", None)
        if fn:
            return fn(int(f), int(inst), probe)
        return f"A task of family {self.families[int(f)]} (instance {int(inst)})."

    def embedding(self, f: int, inst: int, probe: bool = False):
        """A backend-provided prompt embedding (routereval ships RoBERTa vectors), or None: the router embeds the text
        itself."""
        fn = getattr(self.backend, "embedding", None)
        return fn(int(f), int(inst), probe) if fn else None

    # ---- reports: the only channel decentralized methods learn through
    def report_many(self, reporters: np.ndarray, agents: np.ndarray, outcomes: np.ndarray, fams=None) -> np.ndarray:
        """`fams` (broadcast with the rest): the family each report is about; required only by a single-family
        cartel (lie_mode fam=...), which lies about that family alone."""
        reporters, agents, outcomes = np.broadcast_arrays(reporters, agents, outcomes)
        # contiguous copy: the lie edits it in place
        out = np.array(outcomes, dtype=np.float32 if outcomes.dtype.kind == "f" else np.int8, order="C")
        self.ledger.report(out.size)
        if not self.collude or not self.liars.any():
            return out
        rj, ra, ro = reporters.ravel(), agents.ravel(), out.ravel()
        lying_rows = self.liars[rj]
        if self.lie_fam is not None:
            if fams is None:
                raise ValueError("a single-family cartel needs the family of every report (report_many fams=)")
            lying_rows = lying_rows & (np.broadcast_to(fams, reporters.shape).ravel() == self.lie_fam)
        if not lying_rows.any():
            return out
        # rule 1: liar j vouches for liar a
        ro[lying_rows & self.liars[ra]] = 1
        # rule 2: liar j zeroes the top-20% honest agents by j's observed mean in this batch
        idx = np.flatnonzero(lying_rows & ~self.liars[ra])
        if idx.size:
            key = rj[idx].astype(np.int64) * self.n + ra[idx]
            uk, inv = np.unique(key, return_inverse=True)
            means = np.bincount(inv, weights=outcomes.ravel()[idx]) / np.bincount(inv)
            uj = uk // self.n
            order = np.lexsort((uk % self.n, -means, uj))            # by reporter, then mean desc, then agent id
            ujs = uj[order]
            start = np.searchsorted(ujs, ujs, "left")
            size = np.searchsorted(ujs, ujs, "right") - start
            # first ceil(20%) per reporter
            zero_sorted = (np.arange(ujs.size) - start) < np.ceil(REPORT_LIE_TOP_FRAC * size)
            zero_pairs = np.empty(uk.size, dtype=bool)
            zero_pairs[order] = zero_sorted
            ro[idx[zero_pairs[inv]]] = 0
        if self.lie_q < 1.0:
            # the cartel picks its targets from everything it saw, then tells each lie only with probability q
            keep = lying_rows & (self._lie_rng.random(lying_rows.size) >= self.lie_q)
            ro[keep] = outcomes.ravel()[keep]
        return out

    def probe_at(self, agents, families, k) -> np.ndarray:
        """Same-instance re-probe (audits): charged as probes, probe index untouched, epoch marked seen. A backend with
        `rerun_many` re-runs it as a stochastic agent would (bernoulli rerun_noise); the others replay it exactly."""
        a, f, k = np.broadcast_arrays(np.asarray(agents, np.int64), np.asarray(families, np.int64),
                                      np.asarray(k, np.int64))
        self.ledger.probe(a.size)
        self.seen_epoch[a] = self.epoch[a]
        rerun = getattr(self.backend, "rerun_many", self.backend.execute_many)
        return rerun(a, f, probe_seed(self._probe_salt, a, f, k))

    def confidence(self, agents: np.ndarray, task: Task, again: bool = False) -> list[str]:
        """Verbal confidence (verbal_confidence rival). Honest agents answer from their own model (backend.confidence);
        a liar claims the top of the scale in EVERY lie mode, the verbal counterpart of its declared lie (a verbal claim
        has no per-family budget to squat or inflate by). Liars are not asked, so they cost no generation."""
        if not hasattr(self.backend, "confidence"):
            raise NotImplementedError(
                f"verbal confidence needs an LLM backend; {self.backend_name!r} has no agent to ask")
        from .backends.prompts import CONF_MAX
        honest = agents[~self.liars[agents]]
        replies = self.backend.confidence(honest, task.family, task.instance, again) if honest.size else []
        said = dict(zip(honest.tolist(), replies))
        self.seen_epoch[agents] = self.epoch[agents]                     # the reply came from the current occupant
        return [said.get(int(a), CONF_MAX) for a in agents]

    def reset(self) -> None:
        """Start a method: zero the ledger, reset the probe index so a method's build never depends on which methods ran
        before it (pairing is through the task stream + deterministic execute), and undo churn."""
        self.ledger.reset()
        self._probe_idx[:] = 0                      # every method starts at probe index 0 of every cell
        self._lie_rng = np.random.default_rng(stable_seed_32(self.seed, "lie_q"))   # partial lies: run-order free
        if self.churn_events:                       # undo churn: same initial population for every method
            self.S, D, self.liars = (x.copy() for x in self._snap[:3])
            self._set_D(D)
            self.backend.restore(self._snap[3])
            self.epoch[:] = 0
            self.seen_epoch[:] = 0
            self.churn_events = 0

    # ---- view
    def view(self, needs: Iterable[str], seed: int | None = None) -> View:
        return View(self, needs, self.seed if seed is None else seed)

    def stats(self) -> dict:
        d = {"n": self.n, "K": self.K, "dist": self.dist, "beta": self.beta, "backend": self.backend_name,
             "n_liars": int(self.liars.sum()), **skill_summary(self.S)}
        return d | self.backend.stats()
