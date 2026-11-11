"""The de-cloned build (RTE_DECLONE_NEW=1, alone): A (b = 3), E, F, G from grids.DECLONE / DECLONE_FW in place of the
plain live grids, dedup TF-IDF drawn as TF-IDF, and with_s4_10 waiting for all six grids."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

import scripts.figures.lib as lib
from scripts.figures.lib import ROOT, grids, rows, seed_tables
from scripts.figures.lib.pools import not_runnable, source

SIX = ["declone_n1000_def", "declone_n10k_def", "declone_n100k", "fw_declone_n1000", "fw_declone_n10k",
       "fw_declone_n100k"]


def test_source_draws_dedup_tfidf(monkeypatch):
    fixed_cohort = '{"retrieval":"midian","r":10,"reagg":"keep"}'  # fw10_va_fix: the fixed MIDIAN's cohort
    monkeypatch.setattr(lib, "DECLONE_NEW", False)
    assert (source("{}"), source('{"dedup":true}'), source(fixed_cohort)) == ("tfidf", None, "va_cohort")
    monkeypatch.setattr(lib, "DECLONE_NEW", True)
    assert (source("{}"), source('{"dedup":true}'), source(fixed_cohort)) == (None, "tfidf", "va_cohort")
    assert source('{"retrieval":"embed","dedup":true}') == "embed"


def test_pools_hold_every_rival_the_declone_grids_ran(monkeypatch):
    """Decision 54: every rival the de-cloned grids ran joins its pool (MLP at 10^4); at 10^5 TrueSkill refuses and MLP
    did not run (decision 57)."""
    monkeypatch.setattr(lib, "DECLONE_NEW", False)
    assert not_runnable("live", 10**5) == {"trueskill_per_family", "mlp_router"} and not_runnable("live", 1000) == set()
    monkeypatch.setattr(lib, "DECLONE_NEW", True)
    assert not_runnable("live", 10**5) == {"trueskill_per_family", "mlp_router"}
    assert not_runnable("live", 10**4) == set()
    assert not_runnable("replay", 1000) == {"knn_router", "knn_router_online", "mlp_router"}


def test_six_grids_are_the_definitive_declone_grids(monkeypatch):
    from midian.run import blocks, method_specs

    cfg = grids.config()
    assert sorted(sum(grids.DECLONE.values(), grids.DECLONE_FW)) == sorted(SIX)
    for g in SIX[:3]:  # MIDIAN beside the fixed MIDIAN in every block, so rows.swap_fixed pairs every cell
        for blk in blocks(cfg, g):
            specs = [(s["name"], s["params"]) for s in method_specs(blk)]
            assert blk["backend_kwargs"]["declone"] == 36 and ("midian", {}) in specs
            assert ("midian", {"reagg": "keep"}) in specs, g
    monkeypatch.setattr(lib, "DECLONE_NEW", True)  # every framework arm is one of three shortlists
    assert {source(json.dumps(s["params"])) for g in SIX[3:] for blk in blocks(cfg, g) for s in method_specs(blk)} == {
        "tfidf", "embed", "va_cohort"}


def test_gate_waits_for_all_six_with_load_fw(monkeypatch):
    seen = {}

    def complete(g, load=None):
        seen[g] = load
        return g != "declone_n100k"

    monkeypatch.setattr(seed_tables, "complete", complete)
    monkeypatch.setattr(grids, "DECLONE_NEW", False)
    assert grids.with_s4_10(["live_n100k"]) == ["live_n100k"] and not seen
    monkeypatch.setattr(grids, "DECLONE_NEW", True)
    with pytest.raises(SystemExit, match=r"1 de-cloned grids are incomplete: \['declone_n100k'\]"):
        grids.with_s4_10(["declone_n1000_def"])
    assert sorted(seen) == sorted(SIX) and set(seen.values()) == {rows.load_fw}
    monkeypatch.setattr(seed_tables, "complete", lambda g, load=None: True)
    assert grids.with_s4_10(["declone_n1000_def"]) == ["declone_n1000_def"]  # no seed / fix mirror joins


def run(**env):
    code = ("from scripts.figures.lib import NEW, NEW_MATRIX, figspec as S, grids as G\n"
            "from scripts.figures import bar_figs, condensed_figs as C, shortlist_condensed as SC\n"
            "print(NEW, NEW_MATRIX, S.SHORTLIST_BODY['tfidf'], S.AXIS['lift'], sep='|')\n"
            "print(G.LIVE_GRIDS, G.REF_GRIDS['live'], sep='|')\n"
            "gs = ('fw_declone_n10k', 'fw_live_n1000', 'live_n100k', 'declone_n10k_def')\n"
            "print([g for g in gs if G.shortlist_grid('live', g, 0)],\n"
            "      G.shortlist_grid('routereval', 'fw_routereval_5k_norep_cal', 1))\n"
            "print(list(bar_figs.FAMILIES), C.FAMILY, list(C.FIGS), SC.MAIN, sep='|')")
    e = {k: v for k, v in os.environ.items() if k not in ("RTE_SEEDS_4_10", "RTE_DD_NEW", "RTE_DECLONE_NEW")}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**e, "PYTHONPATH": ROOT, **env},
                          capture_output=True, text=True)


def test_flag_alone_replaces_the_live_grids_and_writes_declone_new():
    for other in (dict(RTE_SEEDS_4_10="1"), dict(RTE_SEEDS_4_10="1", RTE_DD_NEW="1"), dict(RTE_DD_NEW="1")):
        r = run(RTE_DECLONE_NEW="1", **other)
        assert r.returncode and "RTE_DECLONE_NEW=1 is a build of its own" in r.stderr
    off, dc = run(), run(RTE_DECLONE_NEW="1")
    assert not off.returncode and not dc.returncode, off.stderr + dc.stderr
    (o1, o2, o3, o4), (d1, d2, d3, d4) = off.stdout.splitlines(), dc.stdout.splitlines()
    assert o1 == "||hashed TF-IDF|gain in task success over hashed TF-IDF"
    assert d1 == "_declone_new||TF-IDF + dedup|gain in task success over TF-IDF + dedup"  # dedup by design: no post hoc
    assert o2 == f"{grids.LIVE_GRIDS}|{grids.REF_GRIDS['live']}" and d2 == f"{grids.DECLONE}|{grids.DECLONE}"
    assert o3 == "['fw_live_n1000', 'live_n100k'] True" and d3 == "['fw_declone_n10k'] True"
    assert o4.startswith("['live', 'bernoulli',") and "B_families_stacked" in o4
    assert d4 == "['live']|['live']|['A_live_stacked']|['va_cohort', 'tfidf', 'embed']"


def test_live_bars_read_b3_only_and_skipped_scripts_refuse(monkeypatch):
    """bar_figs.family_live keeps b = 3 only (the de-cloned grids carry b = 1 / 5 blocks); scripts outside the build
    refuse the flag."""
    from scripts.figures import bar_figs

    seen = []
    df = pd.DataFrame(dict(dist="specialist", b=[1, 3, 5], success=0.5))
    monkeypatch.setattr(bar_figs, "LIVE_GRIDS", {1000: ["g"]})
    monkeypatch.setattr(bar_figs, "pooled", lambda load, grids: df)
    monkeypatch.setattr(bar_figs, "stats_from_rows", lambda d, beta, liar: seen.append(sorted(d.b)) or None)
    bar_figs.family_live([], [])
    assert {tuple(b) for b in seen} == {(3,), ()}  # specialist keeps b = 3 alone; the other shapes have no rows
    monkeypatch.setattr(lib, "DECLONE_NEW", True)
    with pytest.raises(SystemExit, match="A, E, F and G only"):
        lib.refuse_declone()
