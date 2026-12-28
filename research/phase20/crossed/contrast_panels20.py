"""Paired controls with an identical landmark budget for each comparison."""
from base20 import *
import integrate20 as bank
from regime_margins20 import pin_file

STAMP = 'c44e696fe2fc70eb28b613a46b4ae2c14dc56a304556c383c6dcd9851319ffea'
OUT = RUN/'panel_controls_a'

def read_bank():
    data = bank.read()
    parent = bank.OUT/'report'/bank.TAG
    cert = get(pin_file(parent/'verified.json', STAMP))
    for name, h in cert["protocol"].items():
        pin_file(ROOT/name, h)
    predictions = array(pin_file(parent/'forecasts.npz', cert["files"]["forecasts.npz"]))
    for sd, (z, s) in data.items():
        np.testing.assert_array_equal(z['fold'], predictions['fold'+str(sd)])
        previous = dict(zip(predictions['names'].tolist(), predictions[str(sd)].T, strict=True))
        np.testing.assert_array_equal(s["midpoint"], previous["midpoint"])
        s.update(previous)
    records = {rec["key"]: rec for rec in cert["models"]}
    assert len(records) == 96
    return data, records

def build(cols):
    def term(suffix='', seeds=6):
        return .5*np.mean([cols[f'{t}_{level}'+suffix] for level in bank.r.GAMMA
                           for t in range(seeds)], axis=0)
    intact = term()
    chem = term('_chem')
    added = term('_add')
    exchange = term('_swap')
    result = dict(three_real=term('', 3), three_shuffled=term('_shuf', 3),
                  six_real=intact, six_exchanged=exchange, six_drugs=chem,
                  six_additive=added, six_attenuated=term('_mixed'))
    # Subtract the corresponding nuisance forecast within the same test cell.
    result.update(difference_receptor=intact-exchange,
                  difference_beyond_chem=intact-chem,
                  difference_interaction=intact-added,
                  difference_stratum=term('', 3)-term('_shuf', 3),
                  shared_response=.5*(intact+exchange),
                  selective=chem+(intact-exchange),
                  selective_add=added+(intact-exchange))
    return result

def main():
    code = {f: sha(ROOT/f) for f in ['contrast_panels20.py', 'CONTROLS.md', 'integrate20.py',
                                    'base20.py', 'score20.py']}
    data, records = read_bank()
    ledger, result = [], {}
    for sd, (z, p) in data.items():
        arrays = {}
        for c in range(16):
            name = f'{sd}_{c:02d}'
            i, j = cut(z['fold'], c)
            disjoint(z, i, j)
            rec = records[name]
            obs = array(pin_file(bank.OUT/'fits'/(name+'.npz'), rec['forecast']))
            np.testing.assert_array_equal(i, obs['train'])
            np.testing.assert_array_equal(j, obs['test'])
            ledger.append(dict(name=name, parent=STAMP, block=rec["forecast"]))
            for k, v in build(dict(zip(obs['key'].tolist(), obs['values'].T, strict=True))).items():
                if k not in arrays:
                    arrays[k] = np.full(len(z['y']), np.nan)
                assert np.isnan(arrays[k][j]).all()
                arrays[k][j] = v
        assert all(np.isfinite(a).all() for a in arrays.values())
        keep = ['reference', 'midpoint', 'aligned_independent', 'aligned_both_conditional',
                'bank_integrated', 'wide', 'conditional_mixture']
        comp = {k: p[k] for k in keep}
        base = p["aligned_independent"]
        for k, v in arrays.items():
            comp[k] = base + v
        # Parent forecasts must be reproduced before calculating effects.
        for k, previous in zip(['three_shuffled', 'six_real', 'six_drugs', 'six_additive',
                                'six_exchanged', 'shared_response', 'six_attenuated'],
                               ['permuted', 'aligned', 'chemical', 'additive',
                                'counterfactual', 'integrated', 'attenuate'], strict=True):
            np.testing.assert_allclose(comp[k], p['bank_'+previous], atol=1.e-6, rtol=0.)
        result[sd] = z, comp
    sign_report(bank.TAG, OUT, result, 'three_real', code, ledger,
                ['three_shuffled', 'six_drugs', 'six_exchanged', 'six_additive', 'six_real',
                 'aligned_independent', 'bank_integrated'])

if __name__ == "__main__":
    with threadpool_limits(1):
        main()
