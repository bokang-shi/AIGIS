"""Check the 375 correction fits and the archive of original reference models."""

import re
import numpy as np
import support_bindings as local
import support_packet22 as cfg
import rank_train22 as study

ROOT=local.material(study.VARIANT)
REPORT=local.results(study.VARIANT)
INPUT=local.family.material('materialsA')
FILES=('design.json','roles.npz','models.npz','receipt.json')


def verify(folder=ROOT):
    keys={name:cfg.sha(folder/name) for name in FILES}
    plan,receipt=[cfg.load(folder/name) for name in ('design.json','receipt.json')]
    local.check_release(folder,keys,cfg,plan,receipt,study)
    assert plan['inputs'] == cfg.prior.FORMAT and plan['parent'] == receipt['parent'] == study.PARENT
    assert plan['roles'] == keys['roles.npz'] and receipt['output'] == keys['models.npz']
    assert receipt['design'] == keys['design.json'] and plan['layout'] == cfg.LAYOUT
    assert plan['training'] == cfg.TR and plan['outer_training'] == cfg.BANK and plan['base_training'] == 14880
    assert not receipt['extra_outcomes'] and not plan['extra_outcomes']
    assert receipt['models'] == 375 and receipt['earlier_reloaded'] == 750
    assert receipt['replayed'] == cfg.ALL * 30 and receipt['inner_scored'] == cfg.BANK * 25 * 6
    assert tuple(plan['objectives']) == study.loss.OBJECTIVES and tuple(plan['seeds']) == cfg.STARTS
    assert (
        plan['rates'] == study.loss.RATES and plan['weight'] == study.loss.MASS and plan['rounds'] == study.loss.STEPS
    )
    prev, roles = study.parent(INPUT.parent / 'nearA')
    assert prev['versions'] == plan['versions']
    raw = cfg.prior.read_rows(INPUT)
    for a, b in zip(raw[:4], cfg.data.packet(), strict=True):
        np.testing.assert_array_equal(a, b)
    with np.load(folder / 'roles.npz', allow_pickle=False) as z:
        for k, v in roles.items():
            np.testing.assert_array_equal(v, z[k])
        choice = (raw[4][study.CHOICE, raw[1]] % study.BANKS).astype('i4')
        np.testing.assert_array_equal(choice, z['select'])
        assert cfg.sig(choice) == plan['selection']
    with np.load(folder / 'models.npz', allow_pickle=False) as z:
        score = z['margins']
    assert score.shape == (5, 3, 5, cfg.ALL) and score.dtype == np.float64 and np.isfinite(score).all()
    assert cfg.sig(score) == receipt['digest']
    assert len(receipt['cells']) == study.OUTER and receipt['matched_prefixes'] == sum(
        r['matches'] for r in receipt['cells']
    )
    n = 0
    seen = np.zeros(cfg.ALL, 'i4')
    for i, cell in enumerate(receipt['cells']):
        fit, query = study.references(raw, roles, i)
        assert cell['index'] == i and cell['fit'] == cfg.sig(fit) and cell['query'] == cfg.sig(query)
        assert cell['width'] == 95 and cell['trained'] == len(fit) == 18600 and cell['predicted'] == len(query)
        assert 0 <= cell['matches'] <= 5 and cfg.sig(score[:, :, :, query]) == cell['scores']
        assert set(cell['models']) == {f'{m}_{seed}.txt' for m in study.loss.OBJECTIVES for seed in cfg.STARTS}
        for pin in cell['models'].values():
            assert re.fullmatch('[0-9a-f]{64}', pin)
        n += len(cell['models'])
        seen[query] += 1
    assert (seen == 1).all() and n == 375
    return keys
