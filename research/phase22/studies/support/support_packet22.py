"""Training-only support packet and exact historical receptor omissions."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
from support_bindings import FAMILY, BASE
sys.path.insert(0, str(FAMILY))
import assignment_family22 as prior
import f5_data as data

TR, VA, TE = data.TR, data.VA, data.TE
ALL = data.ALL
BLOCKS = 25
STARTS = data.SEEDS
BANK = 18600
LAYOUT = '07a47d83e7e35b9ba256d3d0e3ec6fa3838554da0b93199c9d10ad47878b5d2a'
NAMES = ('c0', 'c1', 'c2', 'c3', 'c4', 'sw', 'lang', 'bert', 'local', 'domain', 'tetra', 'seq')
K = 6
SHARDS = 5
THREADS = 4
VARIANT = 'directA'
OBJECTIVES = ('binary', 'conditional')


def sha(path):
    return data.digest(path)


def sig(value):
    return data.array_digest(value)


def load(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(path.name + '.pending')
    if path.suffix == '.json':
        part.write_text(
            json.dumps(payload, allow_nan=False, indent=1, sort_keys=True) + '\n', encoding='utf8', newline='\n'
        )
    elif path.suffix == '.npz':
        with part.open('wb') as f:
            np.savez_compressed(f, **payload)
    else:
        raise ValueError(path)
    part.replace(path)


def sources():
    methods = [
        'SUPPORT.md',
        'support_packet22.py',
        'support_edges22.py',
        'support_network22.py',
        'support_train22.py',
        'driver_support22.py',
    ]
    base = [
        'family/assignment_family22.py',
        'family/inputs_family22.py',
        'held/portable/f5_data.py',
        'held/portable/materials.json',
    ]
    return {**{k: sha(HERE / k) for k in [*methods, 'support_bindings.py']}, **{k: sha((FAMILY if k.startswith('family/') else BASE)/k.split('/')[-1]) for k in base}}


def partition(pairs, priority):
    # Reproduce the existing 775-row block layout exactly, including final degree correction.
    degree = np.bincount(pairs, minlength=2181)
    active = np.flatnonzero(degree)
    assert len(active) == 1744 and len(pairs) == TR
    order = active[np.lexsort((priority[active], -degree[active]))]
    group = (priority % BLOCKS).astype('i4')
    total = np.zeros(BLOCKS, 'i4')
    for prot in order:
        options = np.flatnonzero(total == total.min())
        index = options[int(priority[prot]) % len(options)]
        group[prot] = index
        total[index] += degree[prot]
    while total.min() != total.max():
        i, j = np.argmax(total), np.argmin(total)
        source = active[group[active] == i]
        dest = active[group[active] == j]
        u, v = np.nonzero(degree[source, None] == degree[None, dest] + 1)
        pick = np.lexsort((priority[dest[v]], priority[source[u]], degree[source[u]]))[0]
        left, right = source[u[pick]], dest[v[pick]]
        group[left] = j
        group[right] = i
        total[i] -= 1
        total[j] += 1
    assert (total == 775).all() and sig(group) == LAYOUT
    return group


def packet(inputs):
    d, t, g, y, priority = prior.read_rows(inputs)
    assignment = partition(t[:TR], priority[0])
    assert len(y) == TR and len(t) == len(d) == len(g) == ALL
    assert len(np.unique(t[-TE:])) == 436 and not np.intersect1d(t[-TE:], t[:TR]).size
    assert np.isin(t[TR : TR + VA], t[:TR]).sum() == 2767
    return SimpleNamespace(d=d, t=t, g=g, y=y, group=assignment)


def rows(raw, fold):
    mask = raw.group[raw.t] == fold
    fit = np.flatnonzero(~mask[:TR]).astype('i4')
    query = np.flatnonzero(mask).astype('i4')
    assert len(fit) == BANK and (query < TR).sum() == 775
    assert not np.intersect1d(raw.t[fit], raw.t[query]).size
    positions = np.r_[fit, query].astype('i4')
    return SimpleNamespace(
        d=raw.d[positions],
        t=raw.t[positions],
        g=raw.g[positions],
        y=raw.y[fit].astype('f'),
        fit=fit,
        query=query,
        positions=positions,
        fold=fold,
    )


def scope(block):
    return dict(
        fold=block.fold,
        reference=sig(block.fit),
        application=sig(block.query),
        training=len(block.y),
        withheld=int((block.query < TR).sum()),
        validation=int(((block.query >= TR) & (block.query < TR + VA)).sum()),
        evaluation=int((block.query >= TR + VA).sum()),
        held=len(np.unique(block.t[len(block.y) :])),
        proteins=len(np.unique(block.t[: len(block.y)])),
        training_positives=int(block.y.sum()),
    )


def setup(inputs, dest):
    raw = packet(inputs)
    counts = np.zeros(ALL, 'i4')
    audit = []
    for j in range(BLOCKS):
        block = rows(raw, j)
        counts[block.query] += 1
        audit.append(scope(block))
    assert (counts == 1).all()
    path = dest / 'roles.npz'
    if not path.exists():
        save(path, dict(outer=raw.group))
    with np.load(path) as z:
        np.testing.assert_array_equal(z['outer'], raw.group)
    spec = dict(
        labelled=TR,
        extra_outcomes=False,
        layout=LAYOUT,
        roles=sha(path),
        inputs=prior.FORMAT,
        source=sources(),
        blocks=audit,
        objectives=OBJECTIVES,
        starts=STARTS,
        budget=BANK,
    )
    spec = json.loads(json.dumps(spec))
    card = dest / 'design.json'
    if card.exists():
        assert spec == load(card)
    else:
        save(card, spec)
    return raw


def kernels():
    result = {name: data.gram(name) for name in NAMES}
    result['chemical'] = 0.54 * result['c0'] + 0.115 * sum(result['c' + str(j)] for j in range(1, 5))
    result['biological'] = 0.55 * result['sw'] + 0.30 * result['domain'] + 0.15 * result['seq']
    result['semantic'] = 0.6 * result['lang'] + 0.4 * result['bert']
    for v in result.values():
        assert v.dtype == np.float32 and np.isfinite(v).all()
        v.setflags(write=False)
    return result
