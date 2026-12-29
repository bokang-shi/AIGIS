"""Verify a local copy of a completed study. No transfer client is required."""
import re
import numpy as np
import family_bindings as local
import near_family22 as n
import retrieve_family22 as r
ROOT=r.LOCAL/n.VARIANT
REPORT=local.results(n.VARIANT)
A=n.a
D=n.data
S=n.s

def validate(folder=ROOT):
    report,plan=[S.get(folder/name) for name in ['receipt.json','design.json']]
    evidence=local.check_release(folder,n.code(),plan['code'])
    assert plan['inputs']==A.FORMAT and not plan['extra_outcomes']
    assert plan['roles'] == evidence['roles.npz'] and report['design'] == evidence['design.json']
    assert report['output'] == evidence['models.npz'] and report['inputs'] == A.FORMAT and not report['extra_outcomes']
    assert report['completed_models'] == 900 and report['cells_completed'] == 150 and report['assigned_per_arm'] == 18
    assert report['reference_counts'] == [18600, 14880] and report['training'] == D.TR
    raw = A.read_rows(r.INPUT)
    for left, right in zip(raw[:4], D.packet(), strict=True):
        np.testing.assert_array_equal(left, right)
    t = raw[1]
    expected = n.assignments(t, raw[-1], D.TR)
    with np.load(folder / 'roles.npz', allow_pickle=False) as z:
        assert set(z.files) == {'inner', 'outer'}
        for key, x in expected.items():
            np.testing.assert_array_equal(z[key], x)
    with np.load(folder / 'models.npz', allow_pickle=False) as z:
        x = z['margins']
        assert x.shape == (6, 2, 3, D.ALL) and np.isfinite(x).all()
        assert D.array_digest(x) == report['digest']
    assert len(report['cells']) == 150
    names = set()
    seen = np.zeros((6, D.ALL), 'i4')
    for i in range(25):
        missing = expected['outer'] == i
        incoming = np.zeros((6, D.TR), int)
        for j in range(6):
            rows, spec, slug = n.cell(raw[:4], expected, i, j, folder)
            count = spec['train']
            apply = rows[-1][count:]
            seen[j, apply] += 1
            incoming[j, rows[-1][:count]] = 1
            assert np.all(missing[t[apply]])
            assert spec['train'] == [18600, 14880][int(j > 0)] and spec['applications'] == len(apply)
            assert int((apply < D.TR).sum()) == 775
            summary = report['cells'][slug]
            assert set(summary['weights']) == {f'{slug}_{key}_{seed}.txt' for key in S.ARMS for seed in D.SEEDS}
            for f, tag in summary['weights'].items():
                assert re.fullmatch('[0-9a-f]{64}', tag)
                names.add(f)
        np.testing.assert_array_equal(incoming[1:].sum(0), 4 * incoming[0])
    assert len(names) == 900 and (seen == 1).all()
    return evidence
