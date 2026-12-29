"""Cross-check the worked examples, public aggregate records and operational timings."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / 'research/phase22/evidence'


def check(actual, expected, title):
    if actual != expected:
        raise ValueError(f'{title} requires {expected}, observed {actual}')


def published(file):
    return json.loads((ROOT / 'docs' / (file + '.json')).read_bytes())


def tsv(path, *fields):
    with (RECORDS / (path + '.tsv')).open(encoding='utf8', newline='') as f:
        rows = {}
        for row in csv.DictReader(f, delimiter='\t'):
            key = tuple(row[k] for k in fields)
            if key in rows:
                raise ValueError(f'Unexpected duplicate {path} {key!r}')
            rows[key] = row
    return rows


def printed(row, fields, digits=6):
    return tuple(round(float(row[k]), digits) for k in fields.split())


def examples():
    gate = (0.8**2 * 0.75, 0.5**2 * 0.50)
    numerator = 2 * gate[0] + 5 * gate[1]
    check(round(numerator / (1 + sum(gate)), 5), 0.98754, 'attention')
    check(round(numerator / (4 + sum(gate)), 5), 0.34419, 'attenuation')
    check(round(math.log1p(sum(gate)), 4), 0.4731, 'message strength')
    check(round(0.75 * 0.64 + 0.25 * 0.25, 4), 0.5425, 'relative weight')
    terms = 2 + 2 + 1.4 * 2 + 0.95 * 2
    check(round((terms + 1.75) * math.log(2), 5), 7.24339, 'two valid slots')
    check(round((terms + 2.95) * math.log(2) + 1.75 * math.log(3), 5), 9.99774, 'three valid slots')
    check(7232 * 3 + 22768 * 2 + 32768, 40000 * 3 - 10000 * 2, 'exact integer offset')
    check(2 * 32768 * 32767, 2147418112, 'signed pair')
    # Integrate the beta density after x = sin²(theta), using only the standard library.
    # For Beta(9.5, 1.5), dx/(d theta) supplies the final sine and cosine factors.
    q = 0.6694371967398653

    def integral(end):
        n = 1024
        step = end / n
        values = [
            math.sin(j * step) ** 18 * math.cos(j * step) ** 2 * (1 if j == 0 or j == n else 2 + 2 * (j % 2))
            for j in range(n + 1)
        ]
        return math.fsum(values) * step / 3

    check(round(integral(math.asin(math.sqrt(q))) / integral(math.pi / 2), 9), 0.05, 'companion lower quantile')
    conf = 0.48 * (0.9 + 0.8 + 0.7 + 0.78) / 4 + 0.24 * 0.3 + 0.18 * 0.4 + 0.1 * 0.5
    check(round(q + 0.2 * 10 / 12 + 0.1 * 10 / 13 + 0.18 * conf, 5), 1.01663, 'companion priority')
    print('Reviewed attention, training loss, integer products and historical companion arithmetic checked')


def acceleration():
    speed = published('release-acceleration')
    check(speed['retained_bank_bytes'], 2399780100, 'resident bytes')
    for name, before, after, kernel, agreement in [
        ('solo', 7.091, 0.620, 11.44, 10.97),
        ('library', 9.020, 2.012, 4.48, 4.55),
        ('batch', 10.925, 3.684, 2.97, 2.88),
        ('selective', 9.976, 3.293, 3.03, 3.45),
        ('large', 33.213, 22.125, 1.50, 1.42),
    ]:
        for model, ratio in [('kernel', kernel), ('agreement', agreement)]:
            case = speed['models'][model]['results'][name]
            times = [statistics.median(case[stage + '_seconds']) for stage in ('standard', 'accelerated')]
            if model == 'kernel':
                check(tuple(round(v, 3) for v in times), (before, after), name)
            check(round(times[0] / times[1], 2), ratio, model + ' ' + name)
    sessions = speed['wheel_check']['sessions']
    check(sum(v['matches'] for v in sessions.values()), 40, 'matched predictions')
    check(sessions['web']['matches'], 7, 'HTTP cases')
    for case, times in [('single', [52.641, 0.764, 0.603, 0.624]), ('library', [2.330, 2.034])]:
        check([r['seconds'] for r in sessions['batch']['runtime_seconds'] if r['case'] == case], times, case)
    print('Accelerated arithmetic, pilot medians, installed timings and parity checked')


def science():
    records = tsv('c2/reporting/metrics', 'method')
    for k, n in [
        ('PPB3_retrained', 0.51),
        ('phase17', 0.49),
        ('breadth_raw_order', 0.51),
        ('breadth_mild_order', 0.53),
        ('breadth_flat_order', 0.54),
    ]:
        check(printed(records[k,], 'n groups hit1'), (100, 85, n), k)
    d = tsv('c2/reporting/breadth', 'role', 'condition')
    counts = [int(d['pooled', k]['positives']) for k in ('one', 'two_to_four', 'five_plus')]
    check(counts, [8444, 4688, 692], 'report counts')
    h = [0.5, 0.35, 0.15]
    w = [p / math.sqrt(n / sum(counts)) for p, n in zip(h, counts)]
    for vals, before, after in [([0.8, 0.4, 0.2], 0.57, 0.46374), ([0.1, 0.5, 0.88], 0.357, 0.49941)]:
        check(round(sum(x * y for x, y in zip(vals, h)), 5), before, 'natural prior')
        check(round(sum(x * y for x, y in zip(vals, w)) / sum(w), 5), after, 'mild shift')
    h6 = tsv('h6/weighting', 'method', 'metric')
    chosen = 'explore_order_reverse_16_0.3_all_0.95'
    for k, expected in [('PPB3', (0.840202, 0.847061, 0.932816)), (chosen, (0.846179, 0.851291, 0.894295))]:
        check(printed(h6[k, 'order'], 'registered arm_mean_of_raw row_mean'), expected, k)
        check(int(h6[k, 'order']['n']), 162821, 'reversals')
    arms = tsv('h6/nested_a/arms', 'method', 'arm')
    paired = tsv('h6/nested_a/paired', 'method', 'against', 'metric')
    deltas = [float(arms[chosen, str(i)]['order']) - float(arms['PPB3', str(i)]['order']) for i in range(1, 7)]
    check(round(statistics.mean(deltas), 6), 0.005977, 'equal screens')
    check(printed(paired[chosen, 'PPB3', 'order'], 'wins low high'), (4, -0.004836, 0.016790), 'registered contrast')
    check(int(arms[chosen, '4']['reversals']), 116277, 'largest screen')
    h1 = tsv('h1/pair_audit', 'method')
    for k, counts, expected in [
        ('conplex', (119, 0, 0, 0, 14538), (0.525999, 0.504059)),
        ('hybrid_certain_selective', (200, 1, 7, 5, 14449), (0.810550, 0.506891)),
    ]:
        row = h1[k,]
        check(printed(row, 'active_only weak_only both ordered_correctly neither'), counts, k)
        check(printed(row, 'panel_mean pair_weighted'), expected, k)
        check(round((counts[0] + counts[3] + 0.5 * counts[4]) / 14657, 6), expected[1], k)
    work = tsv('f5/work/equal', 'method', 'budget')
    check(
        printed(work['ordinary__support_log_180', 'count_Komet'], 'calls reports nonreports'),
        (1629, 1594, 35),
        'fixed calls',
    )
    scores = tsv('f5/work/classification', 'method', 'rule')
    for method, expected in [
        ('Komet', (0.945365, 0.597362, 0.613342)),
        ('AIGIS', (0.918529, 0.765322, 0.715350)),
        ('ordinary__support_log_180', (0.906874, 0.793251, 0.725611)),
        ('eligible_cautious', (0.956197, 0.694337, 0.696069)),
    ]:
        check(printed(scores[method, 'validation_mcc'], 'precision recall mcc'), expected, method)
    pairs = tsv('f5/contrasts/paired', 'experiment', 'method', 'reference', 'metric')
    for term, baseline, delta in [
        ('chemical', 0.758843, 0.172199),
        ('rotated', 0.847316, 0.083726),
        ('distinct', 0.918264, 0.012779),
    ]:
        row = pairs['witness', 'I.ordinary__ligand_aligned_k180', f'I.ordinary__ligand_{term}_k180', 'auc']
        check(printed(row, 'estimate anchor delta'), (0.931042, baseline, delta), term)
    print('Breadth, six-screen reversal weights, mixed Kd panels and held-protein comparisons checked')


def historical():
    history = published('historical-comparisons')
    check(history['independent_blocks'], 30, 'molecular blocks')
    check(printed(history['library'], 'members representatives'), (4581, 4429), 'H library')
    check(printed(history['cohort'], 'n positive_n mixed_n'), (4581, 3699, 1589), 'H scope')
    policies = history['mechanical']
    for row, data in [
        (policies['registered_dominance']['H'], (0.776609, 2755, 303, 3681, 2002)),
        (policies['registered_dominance_admitted']['H'], (0.776485, 2755, 303, 3679, 1943)),
        (policies['whole_library']['previous_prefix'], (0.797877, 2844, 306, 3759, 2032)),
    ]:
        check(printed(row, 'map10 active1 weak1 active10 weak10'), data, 'H decisions')
    for k, data in [('archive', (547, 1660, 204, 16)), ('F', (2, 5, 0, 0))]:
        (row,) = [
            x
            for x in history['contrasts']
            if (x['new'], x['reference'], x['method']) == ('H', k, 'registered_dominance')
        ]
        check(printed(row, 'changed_lists changed_ranks changed_sets changed_leader'), data, 'H versus ' + k)
    rich = published('historical-specialists')
    for key, data in [
        ('archive_related__complete', (0.777567, 2764, 3690, 2041)),
        ('related__complete', (0.777488, 2763, 3689, 2043)),
        ('related__W_complete', (0.777443, 2763, 3688, 2016)),
        ('archive_adaptive__complete', (0.797665, 2839, 3760, 2030)),
        ('adaptive__complete', (0.797795, 2839, 3759, 2032)),
        ('adaptive__W_complete', (0.797756, 2839, 3758, 2008)),
    ]:
        check(printed(rich['scores'][key + '__companions'], 'map10 active1 active10 weak10'), data, key)
    rank = tsv('ranking/original', 'scope', 'method', 'stage', 'reference')
    for method, ref, rows in [
        ('combined', 'ind', [(0.776126, 33, -4), (0.776792, 57, -1), (0.776780, 55, -117)]),
        ('endorsement', 'joint', [(0.820321, 173, 0), (0.821524, 178, 1), (0.821516, 177, -160)]),
    ]:
        for stage, expected in zip(['leader_only', 'leader_and_companions', 'all_three'], rows):
            row = rank['disjoint', method, stage, ref]
            check(printed(row, 'n positive map10 net_a10 net_w10'), (21856, 18164, *expected), method + ' ' + stage)
    print('Historical H, matched specialists and fixed Original decisions checked')


def installed():
    row = tsv('operating_modes/metrics', 'clock', 'method')
    for name, ind, joint, active, weak in [
        ('kernel', 0.678226, 0.709592, 18583, 7453),
        ('average', 0.675950, 0.710494, 18807, 7424),
        ('agreement', 0.680712, 0.714240, 18644, 7358),
    ]:
        check(printed(row['pooled', name + '_independent'], 'map10'), (ind,), name)
        check(printed(row['pooled', name + '_joint'], 'map10 active10 weak10'), (joint, active, weak), name)
    for key, expected in [
        ('independent', (0.675034, 14212, 6655, 162363)),
        ('independent_selective', (0.674788, 14193, 6387, 162650)),
        ('joint', (0.716624, 14748, 7014, 161468)),
        ('joint_selective', (0.716570, 14735, 6734, 161761)),
    ]:
        result = row['late', 'agreement_' + key]
        check(printed(result, 'map10 active10 weak10 unmeasured10'), expected, key)
        check(sum(expected[1:]), 183230, key + ' slots')
    study = tsv('operating_modes/paired', 'clock', 'method', 'reference', 'metric')
    for mode, expected in [('independent', (0.002485, 0.000702, 0.004269)), ('joint', (0.004648, 0.001848, 0.007449))]:
        result = study['pooled', 'agreement_' + mode, 'kernel_' + mode, 'ap']
        check(printed(result, 'mean low high'), expected, mode + ' effect')
        contrast = float(row['late', 'agreement_' + mode]['map10']) - float(row['late', 'kernel_' + mode]['map10'])
        check(round(contrast * 14631 / 18149, 6), expected[0], 'dilution')
    diff = study['late', 'agreement_joint_selective', 'agreement_joint', 'ap']
    check(
        printed(diff, 'lists first membership mean low high'),
        (9735, 0, 6160, -0.000054, -0.000198, 0.000090),
        'Selective',
    )
    print('Agreement pooled comparisons, original denominator and Selective objective checked')


def audit():
    examples()
    acceleration()
    science()
    historical()
    installed()


if __name__ == '__main__':
    audit()
