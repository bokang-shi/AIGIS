"""Historical weak-neighbour filtering after the molecular or library decision.

Use the molecular score spacing as the cost of changing each displayed rank.
The membership of the supplied ten and the order of its protected prefix may
depend on peers. No peers enter the lookup or change the historical labels.
"""
import numpy as np
from scipy.special import log_expit

DEPTH = 48
PREFIX = 3


def adjust(axis, fp, offers, logits, decisions, find):
    """Return ten receptors in the original ID space. No disruption at ranks 1–3."""
    n = len(fp)
    if (axis.shape != (2117,) or axis.dtype.kind not in "iu" or not np.all(axis[1:] > axis[:-1])
            or fp.shape != (n, 5, 256) or fp.dtype != np.uint8 or not 1 <= n <= 160
            or logits.shape != (n, 112) or logits.dtype.kind != "f" or not np.isfinite(logits).all()
            or offers.shape != logits.shape or decisions.shape != (n, 10)):
        raise ValueError("Expected compatible molecular offers and ten final decisions.")
    for ids in (offers, decisions):
        if (ids.dtype.kind not in "iu" or not np.isin(ids, axis).all()
                or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
            raise ValueError("Receptors must be distinct and eligible.")
    idx = np.argsort(-logits, axis=1, kind="stable")
    ids = np.take_along_axis(offers, idx, axis=1)
    gaps = log_expit(np.take_along_axis(logits, idx[:, :DEPTH], axis=1).astype("f8"))
    selected = (ids[:, :, None] == decisions[:, None, :]).any(axis=2)
    extra = np.argsort(selected, axis=1, kind="stable")[:, :DEPTH-10]
    panel = np.column_stack((decisions, np.take_along_axis(ids, extra, axis=1)))
    cols = np.searchsorted(axis, panel)
    mask = np.zeros((n, len(axis)), dtype=bool)
    rows = np.arange(n)[:, None]
    mask[rows, cols] = True
    if mask.sum() != n * DEPTH:
        raise ValueError("Repeated nomination.")
    active, weak = find.similarities(fp, mask)
    for x in (active, weak):
        if (x.shape != mask.shape or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any()):
            raise ValueError("Invalid historical search.")
    a, w = active[rows, cols], weak[rows, cols]
    risk = np.minimum(np.clip((w - .24) / .26, 0, 1), np.clip((w - a) / .15, 0, 1))
    priority = gaps - 1.6 * risk
    priority[:, :PREFIX] = 10000 - np.arange(PREFIX)
    order = np.argsort(-priority, axis=1, kind="stable")[:, :10]
    result = np.take_along_axis(panel, order, axis=1)
    np.testing.assert_array_equal(result[:, :PREFIX], decisions[:, :PREFIX])
    return result
