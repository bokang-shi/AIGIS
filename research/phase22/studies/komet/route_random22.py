"""Conditional biological routing audit after inspecting the first A/B assessment statistics."""

import argparse
from pathlib import Path
from importlib import import_module
import numpy as np

import review_routekm22 as R

M, c, D = R.M, R.c, R.D
TR, V = M.TR, M.V
DRAWS = 32768
CHUNK = 256
SEED = 115021
ORIENTATIONS = [('prefer', 'avoid'), ('eight', 'opposite_eight'), ('nearest', 'further')]
METHODS = ['full', 'half', 'earlier']


def concordance(x, truth):
    differences = x[truth == 1, None] - x[None, truth == 0]
    assert differences.size
    return float(np.mean((differences > 0) + 0.5 * (differences == 0)))


def shuffled(changes, preference, strata, rng, draws=DRAWS):
    n, k = changes.shape
    assert preference.shape == strata.shape == (n,) and set(np.unique(preference)) <= {-1, 1}
    out = np.zeros((draws, k))
    true_mean = np.zeros(k)
    true_var = np.zeros(k)
    mobile = fixed = 0
    for h in np.unique(strata):
        group = strata == h
        block = changes[group]
        width = len(block)
        first = int((preference[group] > 0).sum())
        natural = block.sum(0)
        mean = (2 * first / width - 1) * natural
        true_mean += mean
        if first in (0, width):
            fixed += width
            out += mean
            continue
        mobile += width
        true_var += 4 * first * (1 - first / width) * block.var(0, ddof=1)
        for i in range(0, draws, CHUNK):
            noise = rng.random((min(draws - i, CHUNK), width))
            selected = np.argpartition(noise, kth=first - 1, axis=1)[:, :first]
            piece = 2 * block[selected].sum(1) - natural
            out[i : i + len(piece)] += piece
    assert mobile + fixed == n
    out /= n
    np.testing.assert_allclose(
        out.mean(0), true_mean / n, atol=float(7 * np.sqrt(true_var.max() / draws) / n + 1.0e-10)
    )
    return out, true_mean / n, np.sqrt(true_var) / n, mobile


def orientation(card, values, y, t):
    vector = {k: values['scores'][V:, i] for i, k in enumerate(card['methods'])}
    support = M.study.h.load()
    av = support['A_signals'][-M.N :, 3].max(1)
    bv = support['B_signals'][-M.N :, 3].max(1)
    records = []
    for receptor in np.unique(t):
        use = t == receptor
        truth = y[use]
        if truth.max() == truth.min():
            continue
        assert np.ptp(av[use]) == np.ptp(bv[use]) == 0
        aff = float(0.5 * (av[use][0] + bv[use][0]))
        # Strata are baseline diagnostics. No submitted count or cross-row statistic enters the prediction.
        stratum = int(aff >= 0.15) + int(aff >= 0.45) + 3 * int(use.sum() > 10)
        delta = float(values['max_gap'][receptor])
        rms = float(values['rms_gap'][receptor])
        assert abs(delta - (av[use][0] - bv[use][0])) < 1.0e-6
        raw = np.array([delta if abs(delta) >= M.GAP else 0.0, rms, delta])
        signs = np.sign(raw).astype('i4')
        left = np.array([concordance(vector[M.ROLES[k][0]][use], truth) for k in METHODS])
        right = np.array([concordance(vector[M.ROLES[k][1]][use], truth) for k in METHODS])
        for m, (strong, weak) in enumerate(ORIENTATIONS):
            for i, k in enumerate(METHODS):
                measured = concordance(vector[k + '_' + strong][use], truth) - concordance(
                    vector[k + '_' + weak][use], truth
                )
                assert abs(measured - signs[m] * (left[i] - right[i])) < 1.0e-12
        records.append([stratum, *signs, *list(left - right)])
    table = np.array(records)
    assert table.shape == (422, 7)
    rng = np.random.default_rng(SEED)
    summary = []
    robustness = []
    for index, (better, worse) in enumerate(ORIENTATIONS):
        affected = table[:, 1 + index] != 0
        pref = table[affected, 1 + index].astype('i4')
        effects = table[affected, -3:]
        achieved = pref[:, None] * effects
        n = len(effects)
        for procedure, axis in [('unconditional', np.zeros(n, 'i4')), ('stratified', table[affected, 0].astype('i4'))]:
            null, mu, sigma, mobile = shuffled(effects, pref, axis, rng)
            for j, k in enumerate(METHODS):
                delta = achieved[:, j].mean()
                low, median, high = np.quantile(null[:, j], [0.025, 0.5, 0.975])
                count = int((null[:, j] >= delta - 1.0e-12).sum())
                summary.append(
                    dict(
                        approach=k,
                        chosen=better,
                        control=worse,
                        randomisation=procedure,
                        mixed_total=422,
                        affected=n,
                        assigned_A=int((pref > 0).sum()),
                        assigned_B=int((pref < 0).sum()),
                        permutable=mobile,
                        fixed=n - mobile,
                        draws=DRAWS,
                        difference=delta,
                        global_difference=delta * n / 422,
                        null_expected=mu[j],
                        null_sd=sigma[j],
                        null_low=low,
                        null_median=median,
                        null_high=high,
                        excess=delta - mu[j],
                        at_least_observed=count,
                        one_sided_tail=(1 + count) / (DRAWS + 1),
                    )
                )
        for j, k in enumerate(METHODS):
            g = achieved[:, j]
            assert len(g) > 10
            worst_loo = (g.sum() - g.max()) / (n - 1)
            best_loo = (g.sum() - g.min()) / (n - 1)
            robustness.append(
                dict(
                    approach=k,
                    chosen=better,
                    control=worse,
                    mixed=n,
                    wins=int((g > 0).sum()),
                    losses=int((g < 0).sum()),
                    ties=int((g == 0).sum()),
                    difference=g.mean(),
                    omit_one_min=worst_loo,
                    omit_one_max=best_loo,
                    remove_five_largest=np.sort(g)[:-5].mean(),
                    trimmed_both_five=np.sort(g)[5:-5].mean(),
                )
            )
    return summary, robustness


def grade(pin):
    card, arrays = M.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    output = M.study.ROOT / 'route/random'
    assert not output.exists()
    result = {}
    result['assignment_null'], result['influence'] = orientation(card, arrays, y, t)
    pairs = []
    for k, (a, b) in M.ROLES.items():
        for name in (a, b, k + '_hash', k + '_nearest', k + '_two_routes'):
            pairs.append((k + '_eight', name))
        pairs.append((k + '_rescue_B', k + '_rescue_A'))
    R.I.CORE = tuple(card['methods'][len(R.I.PRIOR) :])
    R.I.title = R.title
    R.I.PAIRTEST = pairs
    _, rows = R.I.grade(engine, card, arrays, y, d, t)
    result['comparators'] = [r for r in rows if (r['method'], r['reference']) in pairs]
    assert len(result['comparators']) == len(pairs) * 7
    output.mkdir()
    files = {}
    for name, data in result.items():
        path = output / (name + '.tsv')
        D.save_rows(path, data)
        files[path.name] = dict(sha256=c.digest(path), rows=len(data))
    D.save_json(
        output / 'manifest.json',
        dict(
            inspected=True,
            seal=pin,
            source=c.digest(Path(__file__)),
            seed=SEED,
            files=files,
            protocol='Retrospective assignment-count randomisation and receptor influence',
            draws=DRAWS,
            development_only=True,
        ),
    )
    for r in result['assignment_null']:
        if r['randomisation'] == 'stratified':
            print(
                r['approach'],
                r['chosen'],
                r['affected'],
                r['assigned_A'],
                r['permutable'],
                *[round(r[k], 6) for k in ('difference', 'null_expected', 'null_low', 'null_high', 'one_sided_tail')],
            )
    print('Verified', c.digest(output / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    with M.study.train.threadpool_limits(1):
        grade(p.parse_args().seal)
