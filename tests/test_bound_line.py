"""Decision 120: the any-agent bound line (rows.any_agent_bound), *_new builds only. It reads oracle_bound{scope:
task} rows (rows.csv + rows.d, read only) and averages them over exactly the oracle line's rows, matched on (n, dist,
Q, declone, seed); where a seed has no bound row nothing is drawn."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from scripts.figures.lib import rows

ROW = dict(n=1000, dist="specialist", Q=1000, beta=0, method="oracle_bound", params='{"scope":"task"}',
           backend_kwargs='{"declone":0}')
ORACLE = pd.DataFrame(dict(n=1000, dist="specialist", Q=[1000, 300, 1000], seed=[1, 1, 2], beta=0.5,
                           backend_kwargs=["{}", None, "{}"]))  # plain live rows store {} (or nothing)


@pytest.fixture
def results(monkeypatch, tmp_path):
    """RESULTS in tmp_path, the bound cache cleared before and after (teardown runs even when a test fails)."""
    monkeypatch.setattr(rows, "RESULTS", str(tmp_path))
    rows._bounds.cache_clear()
    yield tmp_path
    rows._bounds.cache_clear()


def test_bound_averages_the_oracle_rows_and_refuses_a_missing_seed(results, capsys):
    d = results / "oracle_bound_live_n1000"
    (d / "rows.d").mkdir(parents=True)
    pd.DataFrame([dict(ROW, rid=f"r{i}", **r) for i, r in enumerate([
        dict(seed=1, success=0.9), dict(seed=1, Q=300, success=0.7),
        dict(seed=1, params='{"scope":"family"}', success=0.1),
        dict(seed=1, method="oracle", params="{}", success=0.2),  # every bound unit also writes an oracle row
        dict(seed=2, backend_kwargs='{"declone":36}', success=0.5)])]).to_csv(d / "rows.csv", index=False)
    (d / "rows.d" / "a.json").write_text(json.dumps(dict(ROW, seed=2, success=0.8)))
    assert rows.any_agent_bound(ORACLE, "c") == pytest.approx(((0.9 + 0.7) / 2 + 0.8) / 2)  # per seed, then seeds
    assert rows.any_agent_bound(ORACLE.assign(backend_kwargs='{"declone":36}'), "c") is None  # seed 1: none
    assert capsys.readouterr().out == "[bound] c: no any-agent bound row for seeds [1]: line not drawn\n"


def test_no_bound_rows_draw_nothing(results, capsys):
    (results / "oracle_bound_live_n100k" / "rows.d").mkdir(parents=True)  # a grid with nothing stored yet
    assert rows.any_agent_bound(ORACLE, "c") is None
    assert capsys.readouterr().out == "[bound] c: no any-agent bound row for seeds [1, 2]: line not drawn\n"
