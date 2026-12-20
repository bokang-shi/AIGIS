"""Phase XV full-capacity target ranking.

Inference is scoped to one immutable resource root per worker. Training data
and fitted parameters live outside this distribution.
"""

from pathlib import Path


def catalogue(root):
    """Frozen global target order. 'both' marks the 2,117 eligible positions."""
    import pandas as pd
    import numpy as np

    path = Path(root) / "phase13_2026-12-18/competition/outputs/ppb36/axes.tsv"
    table = pd.read_table(path, keep_default_na=False)
    if (
        not np.array_equal(table.t.to_numpy(), np.arange(2637))
        or table.both.dtype.kind != "b"
        or int(table.both.sum()) != 2117
        or not table.target.is_unique
        or not table.accession.is_unique
    ):
        raise ValueError("Unexpected Phase XV protein catalogue")
    return table


from .predictor import Predictor as Predictor
