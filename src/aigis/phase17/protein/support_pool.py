"""Pool finite-library support over receptor donors.

A temperature of zero keeps the original donor prior. A positive log evidence
tilt increases the influence of pharmacologically similar matched donors.
Supported recipients map to themselves and are unaffected by donor tilt.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def support_pool(evidence, projection, temperature=0.0, *, posterior=False):
    """Return a [query x protein] array from a nonnegative [query x donor] matrix.

    Evidence is on the natural-log scale. The model uses positive excess above
    a finite-library threshold, not raw similarities. Projection is [target x
    donor]; its row sums are reliability multipliers, not constrained to one.
    The function accepts dense or sparse evidence. Scaled evidence must not
    exceed 40, which is ample for a finite molecular library of realistic size.
    """
    x = csr_matrix(evidence, dtype=np.float32)
    w = csr_matrix(projection, dtype=np.float32)
    if (
        x.shape[1] != w.shape[1]
        or temperature < 0
        or not np.isfinite(temperature)
        or not np.isfinite(x.data).all()
        or not np.isfinite(w.data).all()
        or np.any(w.data < 0.0)
        or np.any(x.data < 0.0)
        or np.max(x.data, initial=0) * temperature > 40
    ):
        raise ValueError("Expected compatible nonnegative evidence and projection")
    if temperature == 0:
        return (x @ w.T).toarray()
    ex = x.copy()
    ex.data = np.expm1(ex.data * temperature)
    mass = np.asarray(w.sum(1)).reshape(1, -1)
    numerator = (ex @ w.T).toarray()
    missing = mass == 0.0
    if posterior:
        ex.data = (ex.data + 1.0) * x.data
        return ((ex @ w.T).toarray() / (mass + numerator + missing)) * mass
    log_evidence = np.log1p(numerator / (mass + missing)) / temperature
    return log_evidence * mass
