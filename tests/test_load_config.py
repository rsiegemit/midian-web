"""midian.run.load_config: configs/grids/ layout, named sets, the duplicate-key loader, and D1 row ids.

The repo-config tests are cheap (no cells are enumerated); the full enumeration gate is
scripts/checks/grid_fingerprint.py against tests/golden/grid_fingerprints.tsv + grid_fingerprints_d1.tsv."""
import os
import re

import pytest
import yaml

from midian import run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = """\
defaults: {backend: bernoulli, K: [16], liar_select: [random], collude: [true], declared_source: [programmatic],
           lie_mode: [inflate], demand: [uniform], b: [3], Q: 100, seeds: 1-2, exclude: []}
_sets:
  cells: {n: [100], dist: [specialist], beta: [0, 0.5]}
  pair: [random, {name: midian, params: {audit: false}}]
  one: {name: flat_probe_argmax, params: {online: true}}
  both: [{set: pair}, declared_argmax]
"""


def write(tmp_path, files):
    d = tmp_path / "grids"
    d.mkdir()
    for name, text in files.items():
        (d / name).write_text(text)
    return str(d)


def specs(cfg, grid):
    return [run.method_specs(b) for b in run.blocks(cfg, grid)]


def test_set_reference_expands_like_a_yaml_alias(tmp_path):
    """{set: X} in a method list == *X there (a nested list, flattened one level by method_specs); a set may use a
    set (`both`), as the whole method list, like fw10_backfill."""
    alias = yaml.safe_load("""
defaults: {backend: bernoulli, K: [16], liar_select: [random], collude: [true], declared_source: [programmatic],
           lie_mode: [inflate], demand: [uniform], b: [3], Q: 100, seeds: 1-2, exclude: []}
_sets:
  pair: &pair [random, {name: midian, params: {audit: false}}]
  one: &one {name: flat_probe_argmax, params: {online: true}}
grids:
  g: {n: [100], dist: [specialist], beta: [0], methods: [*pair, *one, declared_argmax]}
  h: {n: [100], dist: [specialist], beta: [0], methods: [*pair, declared_argmax]}
""")
    d = write(tmp_path, {"00_base.yaml": BASE, "a.yaml": """grids:
  g: {n: [100], dist: [specialist], beta: [0], methods: [{set: pair}, {set: one}, declared_argmax]}
  h: {n: [100], dist: [specialist], beta: [0], methods: {set: both}}
"""})
    cfg = run.load_config(d)
    assert cfg["grids"]["g"]["methods"] == alias["grids"]["g"]["methods"]
    assert cfg["grids"]["h"] == alias["grids"]["h"]
    assert specs(cfg, "g") == specs(alias, "g") and len(specs(cfg, "g")[0]) == 4
    assert specs(cfg, "h") == specs(alias, "h") and len(specs(cfg, "h")[0]) == 3


def test_use_merges_like_yaml_merge_key(tmp_path):
    """`use: X` == `<<: *X`: the set's keys first, the grid's own keys win."""
    alias = yaml.safe_load("""
_sets: {cells: &cells {n: [100], dist: [specialist], beta: [0, 0.5]}}
grids: {g: {<<: *cells, beta: [0.25], methods: [random]}}
""")
    grid = "grids:\n  g: {use: cells, beta: [0.25], methods: [random]}\n"
    d = write(tmp_path, {"00_base.yaml": BASE, "a.yaml": grid})
    assert run.load_config(d)["grids"]["g"] == alias["grids"]["g"]


def test_mirror_across_files(tmp_path):
    d = write(tmp_path, {"00_base.yaml": BASE,
                         "a.yaml": "grids:\n  src: {use: cells, methods: {set: pair}}\n",
                         "b.yaml": "grids:\n  twin: {mirror_of: src, beta: [0.5]}\n"})
    cfg = run.load_config(d)
    (blk,) = run.blocks(cfg, "twin")
    assert blk["beta"] == [0.5] and blk["n"] == [100]
    assert [s["name"] for s in run.method_specs(blk)] == ["random", "midian"]


@pytest.mark.parametrize("files, err", [
    ({"a.yaml": "grids:\n  g: {use: cells, methods: [random]}\n  g: {use: cells}\n"}, "duplicate key"),
    ({"a.yaml": "grids:\n  g: {use: cells, methods: [random], methods: [midian]}\n"}, "duplicate key"),
    ({"a.yaml": "grids:\n  g: {use: cells, methods: [random]}\n",
      "b.yaml": "grids:\n  g: {use: cells, methods: [random]}\n"}, "defined twice"),
    ({"a.yaml": "defaults: {Q: 5}\ngrids: {}\n"}, "only `grids:`"),
    ({"a.yaml": "grids:\n  g: {use: cells, methods: [{set: nope}]}\n"}, "unknown set"),
])
def test_rejects(tmp_path, files, err):
    d = write(tmp_path, {"00_base.yaml": BASE, **files})
    with pytest.raises((yaml.YAMLError, ValueError, KeyError), match=err):
        run.load_config(d)


def test_row_ids_do_not_depend_on_rte_data(tmp_path, monkeypatch):
    """D1: the id hashes "$RTE_DATA/..." as written; only expand() (the World's view) sees the path."""
    blk = {**yaml.safe_load(BASE)["defaults"], "n": [100], "dist": ["specialist"], "beta": [0.0],
           "backend_kwargs": {"calibrate_from": "$RTE_DATA/S.npy"}}
    blk = run.blocks({"defaults": blk, "grids": {"g": {}}}, "g")[0]
    ids = []
    for root in ("one", "two"):
        (tmp_path / root).mkdir()
        (tmp_path / root / "S.npy").write_bytes(b"")
        monkeypatch.setattr(run, "RTE_DATA", str(tmp_path / root))
        (cell,) = run.cells(blk)
        assert cell["backend_kwargs"] == {"calibrate_from": "$RTE_DATA/S.npy"}
        assert run.expand(cell["backend_kwargs"]) == {"calibrate_from": str(tmp_path / root / "S.npy")}
        ids.append(run.row_id(cell, "random", {}, 1))
        stored = {**{f: cell[f] for f in run.CELL}, "backend_kwargs": run.jkey(cell["backend_kwargs"]),
                  "method": "random", "params": "{}", "seed": 1}
        assert run.rid_of_row(stored) == ids[-1]
    assert ids[0] == ids[1]


# ---------------------------------------------------------------- the repo's config
@pytest.fixture(scope="module")
def cfg():
    return run.load_config()


def test_repo_config_resolves(cfg):
    """Every grid yields blocks and method specs; no grid still says `methods: all`."""
    for g in cfg["grids"]:
        for blk in run.blocks(cfg, g):
            assert blk["methods"] != "all", g
            assert run.method_specs(blk), g


def test_every_grid_has_a_header_tag():
    first = r"(FIG:[A-I](,[A-I])*|NUM|HIST|SUPERSEDED-BY:\w+|PENDING|SMOKE)"
    tag = re.compile(r"^  # \[" + first + r"( \| [^\]]+)?\] .+; read by: .+")
    for f in sorted(os.listdir(os.path.join(ROOT, "configs", "grids")))[1:]:
        lines = open(os.path.join(ROOT, "configs", "grids", f)).read().split("\n")
        for i, ln in enumerate(lines):
            if re.match(r"^  \w+:", ln):
                assert tag.match(lines[i - 1]), f"{f}: {ln.split(':')[0].strip()} has no header tag line"


def undeclared(cfg, frozen):
    """Grids not in `frozen` whose llm blocks omit backend_kwargs.declone, or whose fw_* arms omit dedup (a
    MIDIAN-cohort shortlist is deduplicated by construction). Stating both keeps a row's meaning when defaults flip."""
    from midian.methods.frameworks._common import MIDIAN_COHORTS
    bad = []
    for g in sorted(set(cfg["grids"]) - frozen):
        for blk in run.blocks(cfg, g):
            if blk["backend"] == "llm" and "declone" not in (blk.get("backend_kwargs") or {}):
                bad.append(f"{g}: no declone")
            bad += [f"{g}: {s['name']} no dedup" for s in run.method_specs(blk) if s["name"].startswith("fw_")
                    and "dedup" not in s["params"] and s["params"].get("retrieval") not in MIDIAN_COHORTS]
    return bad


def test_new_grids_state_declone_and_dedup(cfg, tmp_path):
    """Every grid added after tests/golden/grids_before_declone.txt (decision 22, 2026-11-05) states declone, dedup."""
    frozen = set(open(os.path.join(ROOT, "tests", "golden", "grids_before_declone.txt")).read().split())
    assert undeclared(cfg, frozen) == []
    d = write(tmp_path, {"00_base.yaml": BASE.replace("bernoulli", "llm"), "a.yaml": """grids:
  ok: {n: [100], dist: [specialist], beta: [0], backend_kwargs: {declone: 36},
       methods: [{name: fw_crewai, params: {dedup: true}}]}
  bad: {n: [100], dist: [specialist], beta: [0], methods: [{name: fw_crewai, params: {}}]}
"""})
    assert undeclared(run.load_config(d), set()) == ["bad: no declone", "bad: fw_crewai no dedup"]


def test_main_exits_3_when_an_arm_writes_no_row(tmp_path, monkeypatch):
    """A refused or crashed arm writes no row; the unit exits 3 (not 0, which LOCAL launchers log as done, nor 1, a
    flock refusal) so a launcher re-run retries it."""
    d = write(tmp_path, {"00_base.yaml": BASE, "a.yaml": "grids:\n  g: {use: cells, methods: [random]}\n"})
    monkeypatch.setattr(run, "RTE_DATA", str(tmp_path))
    argv = ["--config", d, "--grid", "g", "--workers", "1", "--seeds", "1", "--only", "beta=0"]
    monkeypatch.setattr(run, "run_unit", lambda *a: [])
    assert run.main(argv) is None
    monkeypatch.setattr(run, "run_unit", lambda *a: ["random: RuntimeError: refused"])
    with pytest.raises(SystemExit) as e:
        run.main(argv)
    assert e.value.code == 3


def test_seeds_select_within_each_block(tmp_path, monkeypatch):
    """--seeds picks from each block's planned seeds, never adds seeds to a block (decision 127: a 10^6 fill unit's
    --seeds once wrote 10^7 rows for seeds that block never planned); a seed no block plans is refused."""
    blocks = "blocks: [{n: [100]}, {n: [1000], seeds: 1-4}]"           # n = 100 keeps the default seeds 1-2
    d = write(tmp_path, {"00_base.yaml": BASE, "a.yaml": f"grids:\n  g: {{use: cells, methods: [random], {blocks}}}\n"})
    monkeypatch.setattr(run, "RTE_DATA", str(tmp_path))
    ran = []
    monkeypatch.setattr(run, "run_unit", lambda cell, seed, *a: ran.append((cell["n"], seed)) or [])
    run.main(["--config", d, "--grid", "g", "--workers", "1", "--seeds", "2-3", "--only", "beta=0"])
    assert sorted(ran) == [(100, 2), (1000, 2), (1000, 3)]
    with pytest.raises(SystemExit, match=r"\[9\] not planned"):
        run.main(["--config", d, "--grid", "g", "--seeds", "3,9"])


@pytest.mark.parametrize("name, params", [("llm_supervisor", {"retrieval": "bm52"}),
                                          ("sequential_halving", {"churn_mode": "rebuilt"}),
                                          ("linucb_honest", {"bonus": "owm"})])
def test_a_typo_in_a_string_option_fails_the_arm(name, params):
    """A misspelt option raises instead of running the default arm under a new row id."""
    from midian.methods import load_method
    with pytest.raises(ValueError, match="unknown"):
        load_method(name)(**params)
