"""Standalone array checks. No installed AIGIS models or released data required."""
import json
import numpy as np
if __package__:
    from . import stability20 as s
else:
    import stability20 as s


def exercise():
    rng = np.random.default_rng(78073)
    n = 39
    fp = rng.integers(256, size=(n, 5, 256), dtype='u1')
    raw = np.arange(n).astype('S14')
    neutral = raw.copy()
    clear = np.ones(n, bool)
    # Chains of raw, neutral and identical first-view fingerprints.
    neutral[2] = raw[3]
    fp[4, 0] = fp[3, 0]
    clear[4] = False
    raw[5] = neutral[7]
    fp[9] = fp[5]
    frame = s.plan(fp, raw, neutral, clear)
    assert len(frame.addresses) == 34
    assert np.flatnonzero(~frame.allowed).tolist() == [2, 3, 4]
    np.testing.assert_array_equal(frame.index[[5, 7, 9]], np.tile(frame.index[5], (3, 1)))
    for t in range(2):
        counts = np.bincount(frame.index[frame.addresses, t])
        assert len(counts) == 5 and counts.max() - counts.min() <= 1
    order = np.tile(np.arange(10, dtype='i2'), (n, 1))
    calls = []

    def reissue(indices):
        assert frame.allowed[indices].all()
        calls.append(indices.copy())
        row = order[indices].copy()
        row[indices == 0, :2] = [1, 0]
        row[indices == 1, -1] = 10
        row[indices == 6, 7:9] = [8, 7]
        return row

    result = s.audit(order, fp, raw, neutral, clear, reissue)
    assert len(calls) == 10
    assert result.messages[3]['status'] == 'blocked'
    assert result.messages[3]['leader_changes'] is None
    assert result.messages[0]['status'] == 'changed'
    assert result.messages[6]['status'] == 'unchanged'
    assert json.loads(json.dumps(result.messages)) == result.messages
    np.testing.assert_array_equal(result.retained, frame.allowed * 8)
    assert (result.leader.sum(), result.membership.sum(), result.changed.sum()) == (8, 8, 24)
    j = rng.permutation(n)
    before = s.plan(fp[j], raw[j], neutral[j], clear[j])
    np.testing.assert_array_equal(before.index, frame.index[j])
    repeated = s.audit(order[j], fp[j], raw[j], neutral[j], clear[j],
                       lambda rows: reissue(j[rows]))
    assert repeated.messages == [result.messages[i] for i in j]
    # Add a duplicate. It must never buy a second vote.
    ids = np.r_[np.arange(n), 0, 9, 4]
    copied = s.plan(fp[ids], raw[ids], neutral[ids], clear[ids])
    np.testing.assert_array_equal(copied.index, frame.index[ids])
    assert len(copied.addresses) == len(frame.addresses)
    small = s.audit(order[:9], fp[:9], raw[:9], neutral[:9], clear[:9], None)
    assert not small.retained.any() and small.messages[0]['status'] == 'too_few'
    blocked = s.audit(order, fp, raw, neutral, ~np.ones(n, bool), None)
    assert not blocked.allowed.any() and not blocked.retained.any()
    try:
        s.audit(order, fp, raw, neutral, clear, lambda rows: np.zeros((len(rows), 10), 'i2'))
    except ValueError:
        pass
    else:
        raise AssertionError('A repeated target was accepted')
    return dict(inputs=n, voters=len(frame.addresses), retained=int(result.retained.sum()),
                comparisons=len(calls), no_models=True)


if __name__ == '__main__':
    print(exercise())
