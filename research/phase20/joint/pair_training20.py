"""Portable training for a shared-report edge estimator on supplied records.

The caller authorizes the training source and authenticates the two omissions.
Addresses, role labels, owner codes, and group codes never enter the trees.
There is no network or disk access and no prediction lookup.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Edges:
    """One partition of a training role, with positions local to rows."""

    rows: np.ndarray
    owner: np.ndarray
    bucket: np.ndarray
    left: np.ndarray
    right: np.ndarray
    features: np.ndarray
    omitted: tuple


@dataclass(frozen=True)
class Training:
    features: np.ndarray
    shared: np.ndarray
    weights: np.ndarray
    held: int
    geometry: bool


def _index(values, n):
    return (values.ndim == 1 and values.dtype.kind in 'iu' and len(values)
            and values.min() >= 0 and values.max() < n)


def _check(edges, rows, expected, width):
    left, right = edges.left, edges.right
    n = len(rows)
    if not np.array_equal(rows, edges.rows):
        raise ValueError('Training addresses must match the approved role in order')
    if tuple(sorted(edges.omitted)) != expected:
        raise ValueError('The authenticated omissions do not match the requested training role')
    if edges.owner.shape != (n,) or edges.bucket.shape != (n,):
        raise ValueError('Missing owner or partition')
    if not _index(left, n) or not _index(right, n) or left.shape != right.shape:
        raise ValueError('Unknown contact')
    if np.any(edges.owner[left] == edges.owner[right]):
        raise ValueError('A speaker matches its recipient')
    if np.any(edges.bucket[left] != edges.bucket[right]):
        raise ValueError('A speaker belongs to another supplied library')
    if edges.features.shape[0] != len(left) or edges.features.ndim != 2:
        raise ValueError('Invalid edge feature matrix')
    if not np.isfinite(edges.features).all():
        raise ValueError('Invalid edge feature')
    count = np.bincount(left.astype('i8'), minlength=n)
    if np.any(count == 0) or count.max() > width:
        raise ValueError('Expected one to the maximum allowed number of speakers')
    owners = np.unique(edges.owner, return_inverse=True)[1].ravel()
    pairs = left.astype('i8') * n + owners[right]
    if len(np.unique(pairs)) != len(left):
        raise ValueError('Repeated speaker owner')
    return count


def matrix(fold, group, approved, held, observations, packet, *, geometry=False):
    """Build supervised edge rows using only the three permitted training roles.

    observations(rows) returns a Boolean matrix, True for a measurement of
    either sign. packet(role, layout) returns Edges. Internal forecast features
    must omit both held and role. Pure external geometry has no fitted inputs.
    """
    if type(held) is not int or held not in range(4):
        raise ValueError('Expected an omitted role in 0 through 3')
    if approved.ndim != 1 or approved.dtype != bool:
        raise ValueError('Approval must be a Boolean vector')
    if fold.shape != approved.shape or group.shape != approved.shape:
        raise ValueError('Mismatched training metadata')
    if fold.dtype.kind not in 'iu' or set(fold[approved]) != set(range(4)):
        raise ValueError('Exactly four grouped roles are required')
    unique = np.unique(group[approved], return_inverse=True)[1].ravel()
    assignments = unique * 4 + fold[approved].astype('i8')
    if len(np.unique(assignments)) != len(np.unique(unique)):
        raise ValueError('A linked group crosses training roles')
    use = approved & (fold != held)
    _, inverse, counts = np.unique(group[use], return_inverse=True, return_counts=True)
    discount = np.zeros(len(fold), 'f8' if geometry else 'f4')
    discount[use] = np.minimum(1., np.sqrt(48. / counts[inverse.ravel()]))
    if geometry:
        maximum = 12
        columns = None
    else:
        import peer_interest20 as features
        maximum = 2 * features.K
        columns = features.columns('reports')
    layouts = ('whole' if geometry else 'official', 'hash96', 'near96')
    capacity = int(use.sum()) * len(layouts) * maximum
    labels = np.empty(capacity, 'f4')
    weights = np.empty(capacity, 'f4')
    design = None
    pos = 0
    targets = None
    for role in range(4):
        if role == held:
            continue
        rows = np.flatnonzero(use & (fold == role))
        y = observations(rows.copy())
        if y.dtype != bool or y.ndim != 2 or y.shape[0] != len(rows):
            raise ValueError('Supply Boolean report membership for exactly the requested rows')
        if targets is not None and targets != y.shape[1]:
            raise ValueError('Target axis changed between roles')
        targets = y.shape[1]
        reports = csr_matrix(y)
        for tag in layouts:
            scope = () if geometry else tuple(sorted((held, role)))
            z = packet(role, tag)
            count = _check(z, rows, scope, maximum)
            matrix_part = z.features if geometry else z.features[:, columns]
            if design is None:
                design = np.empty((capacity, matrix_part.shape[1]), 'f2')
            stop = pos + len(z.left)
            design[pos:stop] = matrix_part
            labels[pos:stop] = reports[z.left].multiply(reports[z.right]).getnnz(axis=1) > 0
            w = discount[rows[z.left]]
            if geometry:
                if not np.all(count == maximum):
                    raise ValueError('The external comparison used twelve distinct contacts per row')
            else:
                w = w / count[z.left] / len(layouts)
            weights[pos:stop] = w
            pos = stop
            del z, matrix_part
    if pos == 0 or not np.isfinite(design[:pos]).all():
        raise ValueError('Training content is empty or nonfinite')
    weights = weights[:pos]
    weights /= weights.mean()
    return Training(design[:pos], labels[:pos], weights, held, geometry)


def specification(held, geometry=False, threads=2):
    if type(threads) is not int or threads < 1 or held not in range(4):
        raise ValueError('Invalid CPU budget or role')
    return dict(
        objective='binary' if geometry else 'cross_entropy',
        device='cpu', deterministic=True, force_col_wise=True, max_depth=6,
        num_leaves=18 if geometry else 25, min_data_in_leaf=512, max_bin=127,
        learning_rate=.09 if geometry else .08, feature_fraction=.9 if geometry else .85,
        lambda_l2=5., seed=(347021 if geometry else 287653) + held,
        num_threads=threads, verbosity=-1,
    )


def fit(data, threads=2):
    """One fitted, role-specific LightGBM model. No selection on held scores."""
    import lightgbm as lgb
    settings = specification(data.held, data.geometry, threads)
    rounds = 96 if data.geometry else 110
    sample = lgb.Dataset(data.features.astype('f'), label=data.shared, weight=data.weights)
    model = lgb.train(settings, sample, num_boost_round=rounds)
    if model.current_iteration() != rounds:
        raise ValueError('The supplied training set did not support all rounds')
    return model
