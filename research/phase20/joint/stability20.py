"""Optional, label-free stability counts for one supplied library.

The callback must recompute its ranking on the retained collection. It must
not slice a precomputed full-library ranking or a full-library neighbour graph.
No test result is a probability of molecular activity.
"""
from hashlib import sha256
from types import SimpleNamespace
import numpy as np


PARTS = 5
REPEATS = 2 * PARTS
PRIMARY = (.6288, .1044, .1044, .0812, .0812)


def _identity(values, n):
    s = np.asarray(values)
    if s.shape != (n,) or s.dtype.kind not in 'US':
        raise ValueError('A raw and a neutral connectivity key must accompany each input')
    if np.any(np.char.str_len(s) == 0):
        raise ValueError('Empty connectivity key')
    return s.astype('S')


def _owners(fp, raw, neutral, eligible):
    # Connect raw and neutral keys in the same namespace. Identical primary
    # radius fingerprints also tie records, even across connectivity keys.
    n = len(fp)
    parent = np.arange(n)
    index = {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i in range(n):
        for value in (raw[i], neutral[i], sha256(fp[i, 0]).hexdigest().encode()):
            src = root(i)
            dst = root(index.setdefault(value, i))
            if src != dst:
                parent[src] = dst
    owner = np.array([root(i) for i in range(n)])
    blocked = np.bincount(owner, weights=~eligible) > 0
    allow = ~blocked[owner]
    token = np.array([sha256(row).hexdigest() for row in fp], 'S64')
    rank = np.lexsort((neutral, raw, token))
    rank = rank[allow[rank]]
    _, found = np.unique(owner[rank], return_index=True)
    return owner, allow, rank[np.sort(found)]


def _parts(fp):
    """Split around chemically distant points with deterministic tie handling."""
    def visit(indices, times):
        if times == 1:
            return [indices]
        x = fp[indices]
        count = np.unpackbits(x, axis=2).sum(2).astype('i4')

        def compare(i):
            common = np.unpackbits(x & x[i], axis=2).sum(2).astype('i4')
            return (common / (count + count[i] - common).clip(min=1) * PRIMARY).sum(1)

        a = compare(compare(0).argmin())
        b = compare(a.argmin())
        j = np.lexsort((indices, b - a))
        left = times // 2
        cut = (len(j) * left + times // 2) // times
        return visit(indices[j[:cut]], left) + visit(indices[j[cut:]], times - left)
    return visit(np.arange(len(fp)), PARTS)


def plan(fp, raw, neutral, eligible):
    """Give one hash block and one chemistry block to each approved owner."""
    fp = np.ascontiguousarray(fp)
    n = len(fp)
    eligible = np.asarray(eligible)
    if not n or fp.shape != (n, 5, 256) or fp.dtype != np.uint8:
        raise ValueError('Expected nonempty five-view packed chemistry')
    if eligible.shape != (n,) or eligible.dtype != bool:
        raise ValueError('Expected one approval flag per input')
    raw = _identity(raw, n)
    neutral = _identity(neutral, n)
    owner, allow, reps = _owners(fp, raw, neutral, eligible)
    m = len(reps)
    index = np.full((n, 2), -1, 'i1')
    if m >= 2 * PARTS:
        by_hash = [np.arange(t, m, PARTS) for t in range(PARTS)]
        for j, blocks in enumerate((by_hash, _parts(fp[reps]))):
            held = np.full(n, -1, 'i1')
            for k, block in enumerate(blocks):
                held[owner[reps[block]]] = k
            index[:, j] = held[owner]
            if not np.array_equal(index[:, j] >= 0, allow):
                raise ValueError('Missed or excluded alias in a test')
    return SimpleNamespace(allowed=allow, owners=owner, addresses=reps, index=index)


def subsets(frame):
    """For each deletion, yield the retained positions in original input order."""
    if len(frame.addresses) < 2 * PARTS:
        return
    for trial in range(REPEATS):
        method, held = divmod(trial, PARTS)
        use = frame.allowed & (frame.index[:, method] != held)
        if np.intersect1d(frame.owners[use], frame.owners[~use]).size:
            raise ValueError('An alias crossed a block boundary')
        yield trial, np.flatnonzero(use)


def _rank(array, n):
    order = np.asarray(array)
    if (order.shape != (n, 10) or order.dtype.kind not in 'iu'
            or (order.size and (order.min() < 0 or order.max() > 32766))
            or np.any(np.diff(np.sort(order, axis=1), axis=1) == 0)):
        raise ValueError('Expected ten distinct target IDs per row')
    return order


def _describe(allowed, count, leader, membership, rank):
    if not allowed:
        status, message = 'blocked', 'Identity alert. Excluded from the library check.'
    elif not count:
        status, message = 'too_few', 'Fewer than ten distinct eligible inputs. No check ran.'
    elif leader:
        status = 'changed'
        message = f'The first target changed in {leader} of {count} partial libraries.'
    else:
        status = 'unchanged'
        message = f'The same target ranked first in all {count} partial libraries.'
    return dict(status=status, retained=int(count), leader_changes=int(leader) if count else None,
                membership_changes=int(membership) if count else None,
                order_changes=int(rank) if count else None, message=message)


def measure(reference, alternatives, frame):
    """Summarize held-present answers only. -1 marks omitted positions, never a target."""
    n = len(frame.allowed)
    base = _rank(reference, n)
    trials = np.asarray(alternatives)
    if trials.shape != (REPEATS, n, 10) or trials.dtype.kind != 'i':
        raise ValueError('Expected ten masked alternative rankings')
    retained = np.zeros((REPEATS, n), bool)
    for j, rows in subsets(frame):
        retained[j, rows] = True
        _rank(trials[j, rows], len(rows))
    if np.any(trials[~retained] != -1):
        raise ValueError('An omitted input has an answer')
    count = retained.sum(0)
    if len(frame.addresses) >= 2 * PARTS:
        np.testing.assert_array_equal(count, 2 * (PARTS - 1) * frame.allowed)
    leader = ((trials[:, :, 0] != base[:, 0]) & retained).sum(0)
    rank = ((trials != base).any(2) & retained).sum(0)
    members = ((np.sort(trials, 2) != np.sort(base, 1)).any(2) & retained).sum(0)
    messages = [_describe(*row) for row in zip(frame.allowed, count, leader, members, rank)]
    return SimpleNamespace(messages=messages, retained=count, leader=leader, membership=members,
                           changed=rank, allowed=frame.allowed.copy(), voters=len(frame.addresses))


def audit(reference, fp, raw, neutral, eligible, forecast):
    """Rebuild ten partial libraries and return descriptions only, retaining the original order."""
    frame = plan(fp, raw, neutral, eligible)
    base = _rank(reference, len(frame.allowed)).copy()
    trials = np.full((REPEATS, len(base), 10), -1, 'i2')
    for j, rows in subsets(frame):
        trials[j, rows] = _rank(forecast(rows.copy()), len(rows))
    np.testing.assert_array_equal(reference, base)
    return measure(base, trials, frame)
