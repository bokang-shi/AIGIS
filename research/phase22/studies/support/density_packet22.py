"""The same target omissions as every six-start comparison, using eligible training landmarks only."""

from types import SimpleNamespace
import json
import numpy as np
import support_packet22 as support
from support_bindings import BASE

TR, VA, TE, ALL = support.TR, support.VA, support.TE, support.ALL
BLOCKS, STARTS, BANK, LAYOUT = support.BLOCKS, support.STARTS, support.BANK, support.LAYOUT
SHARDS, THREADS = support.SHARDS, support.THREADS
HERE, FAMILY, prior, data = support.HERE, support.FAMILY, support.prior, support.data
sha, sig, load, save = support.sha, support.sig, support.load, support.save
packet, rows, scope = support.packet, support.rows, support.scope
VARIANT = 'densityA'
OBJECTIVES = ('direct', 'density')
SELF = 0.28


def sources():
    methods = (
        'DENSITY.md',
        'support_packet22.py',
        'density_packet22.py',
        'density_model22.py',
        'density_train22.py',
        'driver_density22.py',
    )
    common = (
        'family/assignment_family22.py',
        'family/inputs_family22.py',
        'held/portable/f5_data.py',
        'held/portable/materials.json',
    )
    return {**{k: sha(HERE / k) for k in [*methods, 'support_bindings.py']}, **{k: sha((FAMILY if k.startswith('family/') else BASE)/k.split('/')[-1]) for k in common}}


def setup(inputs, dest):
    raw = packet(inputs)
    definitions = []
    seen = np.zeros(ALL, 'i4')
    for i in range(BLOCKS):
        b = rows(raw, i)
        seen[b.query] += 1
        definitions.append(scope(b))
    assert (seen == 1).all()
    f = dest / 'roles.npz'
    if not f.exists():
        save(f, dict(outer=raw.group))
    with np.load(f, allow_pickle=False) as z:
        np.testing.assert_array_equal(raw.group, z['outer'])
    result = dict(
        labelled=TR,
        extra_outcomes=False,
        layout=LAYOUT,
        roles=sha(f),
        inputs=prior.FORMAT,
        source=sources(),
        blocks=definitions,
        objectives=list(OBJECTIVES),
        starts=list(STARTS),
        budget=BANK,
    )
    result = json.loads(json.dumps(result))
    path = dest / 'design.json'
    if not path.exists():
        save(path, result)
    assert result == load(path)
    return raw


def kernels():
    # Each transformed element uses only its two endpoints. No population standardisation.
    x = 0.54 * data.gram('c0')
    for j in range(1, 5):
        x += 0.115 * data.gram('c' + str(j))
    C = 0.5 * x**3 + 0.5 * (np.maximum(x - 0.14, 0.0) / 0.86) ** 2
    np.fill_diagonal(C, 1.0)
    del x
    x = 0.47 * data.gram('sw') + 0.24 * data.gram('domain') + 0.10 * data.gram('seq')
    x += 0.10 * data.gram('tetra') + 0.09 * data.gram('local')
    context = 0.6 * data.gram('lang') + 0.4 * data.gram('bert')
    P = 0.7 * (x * x + 0.3 * np.maximum(x - 0.08, 0.0)) + 0.30 * context**11
    np.fill_diagonal(P, SELF)
    for field in (C, P):
        assert np.isfinite(field).all() and field.dtype == np.float32 and field.min() >= 0
        field.setflags(write=False)
    return C, P


def read_basis(K, row, col, floor):
    assert np.array_equal(col, np.unique(col)) and len(col) > 0
    b = np.ascontiguousarray(K[np.ix_(row, col)], dtype='f')
    b /= np.sqrt(np.sum(b * b, axis=1, dtype=np.float64)).clip(floor).astype('f')[:, None]
    assert np.isfinite(b).all()
    return b


def fixed(block, maps):
    n = len(block.y)
    training = []
    query = []
    assignment = {}
    fields = {}
    for kind, key, M, floor in (('drug', block.d, maps[0], 0.65), ('receptor', block.t, maps[1], SELF)):
        eligible, ref = np.unique(key[:n], return_inverse=True)
        ref = ref.ravel().astype('i8')
        assert np.array_equal(eligible[ref], key[:n])
        if kind == 'receptor':
            assert not np.intersect1d(eligible, key[n:]).size
        fit = read_basis(M, eligible, eligible, floor)
        probe = read_basis(M, key[n:], eligible, floor)
        training.append(fit)
        query.append(probe)
        assignment[kind] = ref
        fields[kind] = dict(
            identities=len(eligible),
            basis=sig(eligible),
            fit=sig(fit),
            probe=sig(probe),
            inverse=sig(ref),
        )
    d, t = assignment['drug'], assignment['receptor']
    fields['normalizer_pairs'] = len(training[0]) * len(training[1])
    fields['positive_edges'] = int(block.y.sum())
    return SimpleNamespace(training=tuple(training), query=tuple(query), d=d, t=t, y=block.y, fields=fields)
