"""Decision 132: the energy model's supervisor timings are the FAS-measured constants, so rows timed on another
machine (43 run 2026-11-09/10, ~14x faster for Magentic-One) cannot move D or the quoted energy numbers."""
import pandas as pd

from scripts.analysis import energy

COLS = ["build_probes", "probes_per_task", "tasks_per_task", "build_messages", "messages_per_task",
        "build_comparisons", "comparisons_per_task", "hops_per_task", "wall_clock_per_task"]  # rows' own timing: unused


def test_supervisor_calls_come_from_the_fas_timings(monkeypatch):
    stub = pd.DataFrame(1.0, index=["fw_autogen", "fw_magentic_one", "midian"], columns=COLS)
    monkeypatch.setattr(energy, "rows", lambda *grids, n=1000: stub)
    t = energy.table()
    W = energy.FAS_WALL_CLOCK
    assert t.loc["fw_magentic_one", "sup_call_equiv"] == W["fw_magentic_one"] / W["fw_autogen"]
    assert t.loc["fw_autogen", "sup_call_equiv"] == 1.0 and t.loc["midian", "sup_call_equiv"] == 0.0
