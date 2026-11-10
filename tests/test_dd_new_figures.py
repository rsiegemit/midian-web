"""The dedup build (RTE_DD_NEW=1 on top of RTE_SEEDS_4_10=1): pools.source swaps the two TF-IDF arms, grids.twins
lists the TF-IDF + dedup grids it then draws, and with_s4_10 waits for them."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

import scripts.figures.lib as lib
from scripts.figures.lib import ROOT, grids, rows, seed_tables
from scripts.figures.lib.pools import source

PLAIN, DEDUP = '{}', '{"dedup":true}'
OTHERS = {'{"retrieval":"bm25"}': "bm25", '{"retrieval":"embed","dedup":true}': "embed",
          '{"retrieval":"midian","r":10}': "va_cohort", '{"supervisor":"x"}': None, "nan": "tfidf"}


def test_source_swaps_only_the_tfidf_arms(monkeypatch):
    monkeypatch.setattr(lib, "DD_NEW", False)
    assert (source(PLAIN), source(DEDUP)) == ("tfidf", None)
    assert {p: source(p) for p in OTHERS} == OTHERS
    monkeypatch.setattr(lib, "DD_NEW", True)
    assert (source(PLAIN), source(DEDUP)) == (None, "tfidf")
    assert {p: source(p) for p in OTHERS} == {**OTHERS, "nan": None}


def test_twins_are_the_dedup_tfidf_shortlist_grids():
    from midian.run import blocks, method_specs

    t = set(grids.twins())
    assert {"fw_live_n100_dd", "fw_live_n10k_shapes_dd", "fw_live_n100k_beta01_dd", "fw_live_n10k_cartel_magentic_dd",
            "fw_routereval_5k_dd_norep_cal", "lie_max_fw_n100k_dd"} <= t
    assert not t & {"fw_k_sensitivity_dd", "fw_appendix_dd", "budget_b10_fw_dd", "churn_n1000_fw_dd"}
    cfg = grids.config()
    for g in t:  # every arm of a twin is a framework on TF-IDF + dedup (or the never-drawn 14B supervisor arm)
        specs = [(sp["name"], sp["params"]) for blk in blocks(cfg, g) for sp in method_specs(blk)]
        assert specs and all(m.startswith("fw_") and p.get("dedup") and "retrieval" not in p for m, p in specs), g


def test_gate_waits_for_the_twins_only_under_dd_new(monkeypatch):
    monkeypatch.setattr(grids, "fixes", lambda: [])
    monkeypatch.setattr(grids, "twins", lambda: ["fw_live_n10k_shapes_dd"])
    seen = {}

    def complete(g, load=None):
        seen[g] = load
        return g != "fw_live_n10k_shapes_dd"

    monkeypatch.setattr(seed_tables, "complete", complete)
    monkeypatch.setattr(lib, "SEEDS_4_10", True)
    monkeypatch.setattr(lib, "DD_NEW", False)
    assert grids.with_s4_10(["fw_live_n10k_shapes"]) == ["fw_live_n10k_shapes"]
    monkeypatch.setattr(lib, "DD_NEW", True)
    with pytest.raises(SystemExit, match="fw_live_n10k_shapes_dd"):
        grids.with_s4_10(["fw_live_n10k_shapes"])
    assert seen["fw_live_n10k_shapes_dd"] is rows.load_fw  # the twins are framework rows (rows() drops fw_ arms)


def run(**env):
    code = ("from scripts.figures.lib import NEW, NEW_MATRIX, figspec as S\n"
            "from scripts.figures.lie_max_shortlists import GRIDS\n"
            "print(NEW_MATRIX, GRIDS['tfidf'], S.SHORTLIST_APPENDIX['tfidf'], S.SHORTLIST_LONG['tfidf'], sep='|')\n"
            "print(NEW, S.SHORTLIST_BODY['tfidf'], S.SHORTLIST_ORDER)")
    e = {k: v for k, v in os.environ.items() if k not in ("RTE_SEEDS_4_10", "RTE_DD_NEW")}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**e, "PYTHONPATH": ROOT, **env},
                          capture_output=True, text=True)


def test_flag_needs_seeds_4_10_and_writes_dd_new():
    r = run(RTE_DD_NEW="1")
    assert r.returncode and "set RTE_SEEDS_4_10=1" in r.stderr
    off, new, dd = run(), run(RTE_SEEDS_4_10="1"), run(RTE_SEEDS_4_10="1", RTE_DD_NEW="1")
    (o1, o2), (n1, n2), (d1, d2) = (r.stdout.splitlines() for r in (off, new, dd))
    order = o2.split(" ", 3)[-1]
    assert o2.startswith(" hashed TF-IDF ") and n2.startswith("_new hashed TF-IDF ")
    assert d2.startswith("_dd_new TF-IDF + dedup (post hoc) ") and d2.endswith(order)
    o, n, d = (x.split("|") for x in (o1, n1, d1))  # matrix suffix, lie_max tfidf grid, appendix + long labels
    assert o[:2] == ["", "lie_max_fw_n100k_tfidf"] and n[:2] == ["_new", "lie_max_fw_n100k_tfidf"] and o[2:] == n[2:]
    assert d[:2] == ["_new", "lie_max_fw_n100k_dd"] and all("dedup (post hoc)" in x for x in d[2:])
