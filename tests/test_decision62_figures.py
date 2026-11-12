"""Decision 62 (post hoc, rival side), in the *_new builds only: plain LinUCB stays in the bandit pool where it ran (A),
Figure I's pooled arms are A_max_lie's cross-fitted bars (B), and MIDIAN's reference line is drawn per regime (C).
With no build flag every output is as before."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.figures import condensed_figs as CF
from scripts.figures import lie_max_ab as AB
from scripts.figures import lie_max_fig as LMF
from scripts.figures import lie_max_shortlists as LMS
from scripts.figures import shortlist_condensed as SC
from scripts.figures.lib import figspec as S

SEEDS = pd.Index([1, 2, 3, 4], name="seed")
BANDIT = {"ucb_per_family": 0.70, "thompson_per_family": 0.70, "warm_start_bandit": 0.70, "trueskill_per_family": 0.72,
          "linucb_honest[bonus=own]": 0.75, "warm_start_bandit[n0=0.5]": 0.70}


def cell(fam, plain=None, n=100):
    T = pd.DataFrame(BANDIT, index=SEEDS)
    if plain is not None:
        T["linucb_honest"] = plain
    return {"key": (fam, "specialist", n, "cartel"), "seeds": {3: T}, "raw": {3: {}}}


def test_new_pool_keeps_plain_linucb_where_it_ran(monkeypatch):
    bandit = lambda c: CF.arms_at(c)["best_bandit"][3]
    monkeypatch.setattr(CF, "NEW", "")
    m, _, _, chosen = bandit(cell("live", 0.80))
    assert m == pytest.approx(0.75) and chosen == "linucb_honest[bonus=own] x4"  # the original pool: no plain arm
    monkeypatch.setattr(CF, "NEW", "_new")
    m, _, _, chosen = bandit(cell("live", 0.80))
    assert m == pytest.approx(0.80) and chosen == "linucb_honest x4"
    m, _, _, chosen = bandit(cell("routereval"))  # never ran (the erratum-30 grids): the old pool, said, not INCOMPLETE
    assert m == pytest.approx(0.75) and chosen == "linucb_honest[bonus=own] x4 | not run in this cell: linucb_honest"
    _, _, _, chosen = bandit(cell("live", [0.80, 0.80, 0.80, np.nan]))  # short of a seed: INCOMPLETE, as any member
    assert chosen.endswith("| INCOMPLETE POOL, missing or partial linucb_honest")


def test_I_pooled_arms_are_A_max_lie_bars_only_in_new(monkeypatch, tmp_path):
    """The claim readers lose under the max lie; the claim-free pool members (TrueSkill, LinUCB) do not, and I's
    best-by-mean over the max-lie grid's readers misses them."""
    key = ("live", "specialist", 1000)
    T3 = pd.DataFrame({"warm_start_bandit": 0.50, "warm_start_bandit[n0=0.5]": 0.52}, index=SEEDS)
    C = {key + ("beta0",): {"oracle": (0.86, 0.86, 0.86, "oracle")}, key + ("cartel",): cell("live", 0.80, 1000)}
    old = {"midian": (0.81, 0.01, 3), "best_bandit": (0.52, 0.01, 3), "best_learned": (0.60, 0.02, 3)}
    monkeypatch.setattr(LMF, "max_lie", lambda n: dict(old))
    monkeypatch.setattr(LMF, "standard", lambda n, out: {})
    monkeypatch.setattr(AB, "max_tables", lambda k: ("lie_max_arms_n1000", {("cartel", 3): T3}))
    monkeypatch.setattr(CF, "build", lambda: pytest.fail("the original build reads no A / B cells"))
    for mod in (LMF, CF):
        monkeypatch.setattr(mod, "NEW", "")
    rec, _ = LMF.compute(tmp_path)
    assert "chosen" not in rec and set(rec[rec.key == "best_bandit"].max_lie) == {0.52}
    monkeypatch.setattr(CF, "build", lambda: C)
    for mod in (LMF, CF):
        monkeypatch.setattr(mod, "NEW", "_new")
    rec, _ = LMF.compute(tmp_path)
    ab = AB.compute(C, "A_max_lie").set_index("key").loc["best_bandit"]
    got = rec[(rec.n == 1000) & (rec.key == "best_bandit")].iloc[0]
    assert got.max_lie == ab.max_lie == pytest.approx(0.80) and got.chosen == ab.chosen == "linucb_honest x4"
    assert got.seeds == 4 and got.se == pytest.approx(ab.ci_hi - ab.max_lie)
    assert set(rec[rec.n == 10000].key) == {"midian"}  # A_max_lie has no 10^4 cell here: no pooled bar, no fallback


REF = pd.DataFrame(
    {"oracle": 0.86, "random": 0.44, S.NAME["midian_ref"]: [0.836, 0.828]},
    index=pd.MultiIndex.from_tuples([(100000, "beta0"), (100000, "cartel")], names=["n", "regime"]),
)
SUMMARY = pd.DataFrame(dict(n=100000, regime=["beta0", "cartel"], shortlist="tfidf", mean=[0.6, 0.5], best=0.7,
                            star=False, k=10))


@pytest.mark.parametrize("draw", ["by_n", "fig_F"])
def test_midian_line_per_regime_only_in_new(monkeypatch, tmp_path, draw):
    seen = []  # the MIDIAN line's segments: (x0, x1, y)
    monkeypatch.setattr(S, "ref", lambda ax, x0, x1, y, key="midian_ref": key == "random" or seen.append((x0, x1, y)))
    run = {
        "by_n": lambda: SC.by_n(SUMMARY, REF, "E", ["tfidf"], S.SHORTLIST_APPENDIX, "appendix", "n", 3, tmp_path),
        "fig_F": lambda: SC.fig_F(SUMMARY, REF, "F", S.SHORTLIST_APPENDIX, "appendix", tmp_path),
    }[draw]
    monkeypatch.setattr(SC, "NEW", "")
    run()
    assert [y for *_, y in seen] == [0.836]  # one honest line over the whole group
    seen.clear()
    monkeypatch.setattr(SC, "NEW", "_new")
    run()
    w = 0.86 / 2 if draw == "by_n" else 0.38
    assert seen == [(pytest.approx(-w), pytest.approx(0.0), 0.836), (pytest.approx(0.0), pytest.approx(w), 0.828)]


def test_F_max_lie_uses_the_cartel_lines_only_in_new(monkeypatch, tmp_path):
    lines = REF.reset_index().melt(["n", "regime"], var_name="arm", value_name="mean")
    d = lines.assign(shortlist="-", seeds=3, rerun_outstanding=False)
    bar = dict(n=100000, name="TF-IDF", variant="tfidf", mean=0.5, best=0.6, strict=0.4, k=6, seeds=3)
    monkeypatch.setattr(SC, "load", lambda family="live": d)
    monkeypatch.setattr(LMS, "shortlist", lambda k, g: dict(bar, shortlist=k) if k == "tfidf" else None)
    f = pd.DataFrame(dict(regime=["cartel"], shortlist=["tfidf"], mean=[0.55], best=[0.65], variant=["tfidf"]))
    for new, want in (("", 0.836), ("_new", 0.828)):
        f.to_csv(tmp_path / f"F_shortlists_1e5{new}.csv", index=False)
        monkeypatch.setattr(LMS, "NEW", new)
        _, orc = LMS.compute(tmp_path)
        assert dict(zip(orc.key, orc.value)) == {"oracle": 0.86, "random_line": 0.44, "midian_ref": want}
