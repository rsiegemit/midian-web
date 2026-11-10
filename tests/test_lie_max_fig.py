"""Figure I's standard-lie best framework is the declared top-k pair, as its max-lie bar (erratum 34)."""
import pandas as pd

from scripts.figures import lie_max_fig


def test_standard_tick_is_the_declared_top_k_framework(tmp_path, monkeypatch):
    pd.DataFrame(dict(group=["n = 1,000"], regime=["cartel"], b=["3"], key=["best_framework"], value=[0.62])).to_csv(
        tmp_path / "A_live_allb.csv", index=False)
    (tmp_path / "shortlist").mkdir()
    pd.DataFrame(dict(n=[1000] * 3, shortlist=["declared", "declared", "dense"], regime=["cartel"] * 3,
                      dist=["specialist"] * 3, arm=["adk", "oracle", "magentic"], mean=[0.55, 0.86, 0.62])).to_csv(
        tmp_path / "shortlist" / "live.csv", index=False)
    monkeypatch.setattr(lie_max_fig, "AGG", str(tmp_path))
    monkeypatch.setattr(lie_max_fig, "NEW", "")
    assert lie_max_fig.standard(1000, tmp_path)["best_framework"] == 0.55
