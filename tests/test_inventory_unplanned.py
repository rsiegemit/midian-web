"""cluster/ops/inventory.unplanned (decisions 127, 131): rows whose (n, seed) no block of their own grid plans."""
import pandas as pd

from cluster.ops.inventory import unplanned


def test_rows_beyond_each_blocks_plan():
    cfg = {"defaults": {"seeds": "1-2"},
           "grids": {"g": {"n": [100], "blocks": [{}, {"n": [1000], "seeds": "1-4"}]}, "m": {"mirror_of": "g"}}}
    have = pd.DataFrame({"grid": ["g", "g", "g", "m", "other"], "n": ["100", "100", "1000.0", "100", "100"],
                         "seed": ["2", "3", "3", "3", "9"], "method": ["random"] * 5})
    assert unplanned(have, cfg).index.tolist() == [1, 3]       # n = 100 plans seeds 1-2 only; "other" is unconfigured
