"""Figure-pipeline gates and shared rules: no silent switch back from the erratum-30 grids, completeness and
de-duplication on the full cell key, lie_max_fig's labels, the mixed-framework-set mark, decision 67's shared seeds and
the shared one-line rules (liar_free, full_seed, self_described)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from midian.run import row_id
from scripts.figures import lie_max_fig as LMF
from scripts.figures import shortlist_condensed as SC
from scripts.figures import shortlist_figs as SF
from scripts.figures.lib import grids, rows, seed_tables
from scripts.figures.lib.pools import full_seed
from scripts.figures.lib.regimes import liar_free

from .test_midian_fix_figures import planned_cell


def test_erratum30_incomplete_stops_the_build(monkeypatch):
    monkeypatch.setattr(seed_tables, "complete", lambda g, load=None: True)
    assert seed_tables.switched() == set(grids.ERRATUM30)
    monkeypatch.setattr(seed_tables, "complete", lambda g, load=None: g != "replay_1e6_split_cal")
    with pytest.raises(SystemExit, match="replay_1e6_split_cal"):
        seed_tables.switched()


def test_h30_incomplete_stops_the_build(monkeypatch):
    monkeypatch.setattr(seed_tables, "complete", lambda g, load=None: True)
    SF.h30()
    monkeypatch.setattr(seed_tables, "complete", lambda g, load=None: g != "routereval_mmlu_norep_cal")
    with pytest.raises(SystemExit, match=r"1 erratum-30 RouterEval grids are incomplete: \['routereval_mmlu_norep_cal"):
        SF.h30()


def test_complete_needs_every_declared_channel(monkeypatch):
    spec = {"name": "midian", "params": {}}
    cells = [planned_cell(declared_source=s) for s in ("self_described", "programmatic")]
    rids = [row_id(c, "midian", {}, 1) for c in cells]
    monkeypatch.setattr(seed_tables, "plan", lambda g: [(c, spec, 1) for c in cells])
    for have, done in ((rids[:1], False), (rids, True)):
        monkeypatch.setattr(seed_tables, "_done", {})
        assert seed_tables.complete("g", load=lambda g: pd.DataFrame(dict(rid=have))) is done


def test_load_fw_keeps_both_declared_channels(monkeypatch, tmp_path):
    base = dict(planned_cell(), backend_kwargs="{}", seed=1, method="fw_crewai", params="{}")
    df = pd.DataFrame([dict(base, declared_source=s, rid=r, success=v)
                       for s, r, v in (("self_described", "a", 0.5), ("programmatic", "b", 0.7))])
    (tmp_path / "g" / "rows.d").mkdir(parents=True)
    df.to_csv(tmp_path / "g" / "rows.csv", index=False)
    (tmp_path / "g" / "rows.d" / "a.json").write_text(json.dumps(dict(base, declared_source="self_described",
                                                                      success=0.5)))  # rows.d twin of rid a
    monkeypatch.setattr(rows, "RESULTS", str(tmp_path))
    got = rows.load_fw("g")
    assert sorted(got.declared_source) == ["programmatic", "self_described"] and len(got) == 2


def test_lie_max_drops_unmapped_variants_and_reads_any_params_spelling(monkeypatch):
    x = pd.DataFrame(dict(rid=list("abcd"), b=3, n=1000, dist="specialist", beta=0.5, liar_select="low_skill_first",
                          seed=1, method=["midian", "midian", "knn_router", "oracle"],
                          params=["{}", '{"audit":false}', '{"online": true}', "{}"], success=[0.8, 0.2, 0.6, 0.9]))
    fw = pd.DataFrame(columns=["method", "seed", "success"])
    monkeypatch.setattr(LMF, "rows", lambda g: fw if "_fw_" in g else x)
    got = LMF.max_lie(1000)
    assert got["midian"][0] == 0.8  # MIDIAN w/o audits is not folded into the MIDIAN bar
    assert got["best_learned"][0] == 0.6 and set(got) == {"midian", "best_learned", "oracle"}


def test_mixed_framework_sets_print_incomplete(capsys):
    bars = pd.DataFrame(dict(n=[10, 10, 100, 100], k=[9, 9, 10, 9]))
    SC.mixed_k("X", bars)
    assert capsys.readouterr().out == "[X] INCOMPLETE: bars of one n average different framework sets (k by n: " \
                                      "{100: [9, 10]})\n"
    SC.mixed_k("X", bars[bars.n == 10])
    assert capsys.readouterr().out == ""


def test_shared_seeds_puts_midian_of_both_regimes_on_common_seeds():
    s = lambda seeds: pd.Series(0.7, index=pd.Index(seeds, name="seed"))
    cells = {
        (10, "strong_to_weak", "beta0"): {"ref": {"midian": s(range(1, 11)), "oracle": s(range(1, 11))}},
        (10, "strong_to_weak", "cartel"): {"ref": {"midian": s(range(1, 6)), "oracle": s(range(1, 6))}},
        (10, "strong_to_weak", "beta025_random"): {"ref": {"midian": s(range(1, 11))}},
        (100, "strong_to_weak", "beta0"): {"ref": {"midian": s(range(1, 11))}},  # no cartel cell: unchanged
    }
    SF.shared_seeds(cells)
    seeds = {k[::2]: {m: list(v.index) for m, v in c["ref"].items()} for k, c in cells.items()}
    assert seeds[(10, "beta0")] == {"midian": [1, 2, 3, 4, 5], "oracle": list(range(1, 11))}  # oracle: drawn once
    assert seeds[(10, "cartel")] == {"midian": [1, 2, 3, 4, 5], "oracle": [1, 2, 3, 4, 5]}
    assert seeds[(10, "beta025_random")] == seeds[(100, "beta0")] == {"midian": list(range(1, 11))}


def test_shared_rules():
    q = pd.DataFrame(dict(liar_select=["random", "low_skill_first", "random"], v=[1, 2, 3]))
    assert list(liar_free(q, "beta0").v) == [1, 3] and list(liar_free(q, "cartel").v) == [1, 2, 3]
    seeds = pd.Series([3, 2, 10, 10])
    assert list(full_seed(seeds, pd.Series(["a", "a", "b", "b"]))) == [True, False, True, True]
    assert list(full_seed(seeds)) == [False, False, True, True]
    d = pd.DataFrame(dict(declared_source=["self_described", "programmatic", None]))
    assert len(rows.self_described(d)) == 2 and rows.self_described(d.drop(columns="declared_source")).shape == (3, 0)
