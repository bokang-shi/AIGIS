"""Verify a local copy of a completed study. No transfer client is required."""
import re
import numpy as np
import family_bindings as local
import assignment_family22 as a
import learn_family22 as l
data=l.data
LOCAL=local.material()
ROOT=LOCAL/l.VARIANT
INPUT=LOCAL/'materialsA'
REPORT=local.results(l.VARIANT)

def check_reproducible(folder=ROOT):
    report,plan=[l.get(folder/name) for name in ['receipt.json','design.json']]
    evidence=local.check_release(folder,l.code(),plan['code'])
    assert plan['inputs']==a.FORMAT and not plan['extra_outcomes']
    assert report['design'] == evidence['design.json'] and report['output'] == evidence['models.npz']
    assert plan['roles'] == evidence['roles.npz'] and report['inputs'] == a.FORMAT
    assert not report['extra_outcomes'] and report['completed_models'] == 270 and report['cells_completed'] == 45
    assert report['training'] == 15500 and report['held'] == 3875 and report['assigned_per_arm'] == 9
    raw, roles, audit = a.state(INPUT)
    for original, copy in zip(data.packet(), raw, strict=True):
        np.testing.assert_array_equal(original, copy)
    assert set(report['cells']) == {name + '_b' + str(fold) for fold in range(5) for name in l.NAMES}
    weights = set()
    for key, block in report['cells'].items():
        assert set(block['weights']) == {f'{key}_{arm}_{seed}.txt' for arm in l.ARMS for seed in data.SEEDS}
        for k, v in block['weights'].items():
            assert re.fullmatch('[0-9a-f]{64}', v)
            weights.add(k)
    assert len(weights) == 270
    t = raw[1]
    degree = np.bincount(t[: data.TR], minlength=2181)
    training = degree > 0
    histogram = {}
    with (
        np.load(folder / 'roles.npz', allow_pickle=False) as lab,
        np.load(folder / 'models.npz', allow_pickle=False) as values,
    ):
        assert set(lab.files) == set(values.files) == set(l.NAMES)
        for name in l.NAMES:
            np.testing.assert_array_equal(roles[name], lab[name])
            payload = values[name]
            assert payload.shape == (2, 3, data.ALL) and np.isfinite(payload).all()
            assert data.array_digest(payload) == report['digest'][name]
            assert data.array_digest(lab[name]) == plan['assignments'][name]['assignment']
            for role in ['eligible', 'validation', 'scored']:
                for metric in ['nearest', 'weighted', 'close']:
                    assert (
                        abs(plan['assignments'][name]['removed'][role][metric] - audit[name]['removed'][role][metric])
                        < 1e-6
                    )
            found = np.zeros(data.ALL, int)
            for fold in range(5):
                rows, info = l.define(raw, roles, name, fold, folder)
                test = rows[-1][info['train'] :]
                assert len(test) == info['applications']
                found[test] += 1
                group = (name[-1], fold)
                profile = np.bincount(degree[(roles[name] == fold) & training], minlength=degree.max() + 1)
                if group in histogram:
                    np.testing.assert_array_equal(histogram[group], profile)
                else:
                    histogram[group] = profile
            assert np.all(found == 1)
    return evidence
