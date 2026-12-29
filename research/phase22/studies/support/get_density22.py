"""Verify the fitted study in place. No transport client or machine-specific inputs."""

import re
import numpy as np

import support_bindings as local
import density_packet22 as cfg

ROOT=local.material(cfg.VARIANT)
REPORT=local.results(cfg.VARIANT)
INPUT=local.family.material('materialsA')
FILES=('design.json','roles.npz','models.npz','receipt.json')


def verify(folder=ROOT):
    keys={name: cfg.sha(folder/name) for name in FILES}
    plan,receipt=[cfg.load(folder/name) for name in ('design.json','receipt.json')]
    local.check_release(folder,keys,cfg,plan,receipt)
    assert (
        plan['roles'] == keys['roles.npz']
        and receipt['output'] == keys['models.npz']
        and receipt['design'] == keys['design.json']
    )
    assert (
        plan['labelled'] == receipt['training_labels'] == cfg.TR
        and not receipt['extra_outcomes']
        and not plan['extra_outcomes']
    )
    assert receipt['scored_by'] == 6 and receipt['training'] == cfg.BANK and receipt['completed_models'] == 150
    assert (
        len(receipt['cells']) == cfg.BLOCKS
        and tuple(receipt['objectives']) == cfg.OBJECTIVES
        and tuple(receipt['starts']) == cfg.STARTS
    )
    raw = cfg.packet(INPUT)
    for a, b in zip((raw.d, raw.t, raw.g, raw.y), cfg.data.packet(), strict=True):
        np.testing.assert_array_equal(a, b)
    with np.load(folder / 'roles.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['outer'], raw.group)
    with np.load(folder / 'models.npz', allow_pickle=False) as z:
        score = z['margins']
        assert score.dtype == np.float32 and score.shape == (2, 3, cfg.ALL) and np.isfinite(score).all()
        assert cfg.sig(score) == receipt['digest']
    expected = set()
    use = np.zeros(cfg.ALL, 'i4')
    for i in range(cfg.BLOCKS):
        block = cfg.rows(raw, i)
        role = cfg.scope(block)
        cell = receipt['cells'][f'block{i}']
        assert plan['blocks'][i] == cell['scope'] == role
        assert role['training'] == 18600 and role['withheld'] == 775 and len(cell['models']) == 6
        terms = cell['terms']
        size1 = len(np.unique(raw.d[block.fit]))
        size2 = len(np.unique(raw.t[block.fit]))
        assert terms['drug']['identities'] == size1 and terms['receptor']['identities'] == size2
        assert terms['normalizer_pairs'] == size1 * size2 and terms['positive_edges'] == int(raw.y[block.fit].sum())
        use[block.query] += 1
        for j, mode in enumerate(cfg.OBJECTIVES):
            for k, seed in enumerate(cfg.STARTS):
                tag = f'b{i:02d}_{mode}_{seed}'
                model = cell['models'][tag]
                assert model['weights'] == tag + '.pt'
                assert re.fullmatch('[0-9a-f]{64}', model['digest']) and re.fullmatch('[0-9a-f]{64}', model['record'])
                assert model['scores'] == cfg.sig(score[j, k, block.query])
                expected.add(model['digest'])
    assert (use == 1).all() and len(expected) == 150
    return keys
