"""Verify a local copy of a completed study. No transfer client is required."""
import numpy as np
import family_bindings as local
import retrieve_family22 as r
import route_family22 as m
ROOT=r.LOCAL/m.VARIANT
REPORT=local.results(m.VARIANT)
PARENT=r.ROOT
D=m.D

def validate():
    receipt=m.s.get(ROOT/'receipt.json')
    evidence=local.check_release(ROOT,m.code(),receipt['code'])
    assert receipt['parent']==m.parent_signature() and receipt['inputs']==m.a.FORMAT
    assert receipt['output'] == evidence['models.npz'] and receipt['issued'] == 45 * 6 * D.TE
    assert receipt['replayed'] == 9 * 6 * D.ALL and not receipt['trained'] and not receipt['reviewed_outcomes']
    assert (
        len(receipt['blocks']) == 45
        and sum(row['replayed'] for row in receipt['blocks'].values()) == receipt['replayed']
    )
    m.setup(PARENT)
    t = D.packet()[1][-D.TE :]
    with (
        np.load(PARENT / 'roles.npz', allow_pickle=False) as roles,
        np.load(PARENT / 'models.npz', allow_pickle=False) as old,
        np.load(ROOT / 'models.npz', allow_pickle=False) as new,
    ):
        assert set(new.files) == set(old.files) == set(m.s.NAMES)
        for name in m.s.NAMES:
            fields = new[name]
            assert fields.shape == (5, 2, 3, D.TE) and D.array_digest(fields) == receipt['arrays'][name]
            chosen = fields[roles[name][t], :, :, np.arange(D.TE)].transpose(1, 2, 0)
            np.testing.assert_array_equal(chosen, old[name][:, :, -D.TE :])
    print('Original feature prefixes', sum(item['features'] for item in receipt['blocks'].values()), 'of 45')
    return evidence
