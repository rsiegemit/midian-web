"""job_time.minutes: the per-size table, raised to 1.5 x the grid's own cell p95 when it has rows (decision 42)."""
import pandas as pd

from cluster.slurm.job_time import minutes


def test_own_rows_raise_the_walltime_never_lower_it(tmp_path, monkeypatch):
    monkeypatch.setattr("midian.config.RTE_DATA", str(tmp_path))
    (tmp_path / "results").mkdir()
    pd.DataFrame({"size": ["n100k"], "method": ["fw_maf"], "p95": [40.0]}).to_csv(tmp_path / "results/job_sizing.csv")
    assert minutes("fw_live_n100k_x", "fw_maf") == 60                                  # no rows: 1.5 x 40, floor 1 h
    (tmp_path / "results/fw_live_n100k_x").mkdir()
    cells = pd.DataFrame({"method": ["fw_maf"] * 3 + ["fw_autogen"], "Q": 300, "wall_clock_per_task_total": 2.0,
                          "wall_clock_build": [5400.0, 6000.0, 6600.0, 60000.0]})       # cells of 100, 110, 120 min
    cells.to_csv(tmp_path / "results/fw_live_n100k_x/rows.csv")
    assert minutes("fw_live_n100k_x", "fw_maf") == 178                                 # 1.5 x p95(100,110,120) = 178.5
    pd.DataFrame({"size": ["n100k"], "method": ["fw_maf"], "p95": [400.0]}).to_csv(tmp_path / "results/job_sizing.csv")
    assert minutes("fw_live_n100k_x", "fw_maf") == 600                                 # table larger: kept
