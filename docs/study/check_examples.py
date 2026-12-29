"""Compare the printed observations to seven verified public-example prediction folders.

Defaults to examples/research/outputs. A private run may also use name/result.
Run aigis-research verify on each result first. This helper stores no predictions.
No model, network, benchmark or private path is required to build the books.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from example_trace import audit as audit_trace
from observed import ADMISSIONS, FIRSTS, LIBRARY, REVIEWED, SELECTIVE, SINGLE
from study_checks import audit as audit_public_tables

ROOT = Path(__file__).resolve().parents[2]


def match(condition, label):
    if not condition:
        raise ValueError(label)


def matches(observed, expected, name):
    if isinstance(expected, float):
        match(observed is not None and abs(observed - expected) <= 0.000000501, name)
    else:
        match(observed == expected, name)


def rows_from_receipt(folder, name):
    path = folder / name
    if (path / 'result').is_dir():
        path = path / 'result'
    if (folder / 'verification.json').is_file():
        reg = json.loads((folder / 'verification.json').read_bytes())['examples'][name]
        sig = hashlib.sha256((path / 'complete.json').read_bytes()).hexdigest()
        match(sig == reg['receipt_sha256'], name + ' release receipt')
    sample = json.loads((ROOT / 'examples/research' / f'{name}.json').read_bytes())
    canonical = json.dumps(sample, sort_keys=True, separators=(',', ':')) + '\n'
    key = hashlib.sha256(canonical.encode()).hexdigest()
    receipt = json.loads((path / 'complete.json').read_bytes())
    match(receipt['request_sha256'] == key, name + ' request')
    for field in ['status.tsv', 'predictions.json', 'targets.tsv']:
        match(hashlib.sha256((path / field).read_bytes()).hexdigest() == receipt['files'][field], field)
    info = json.loads((path / 'predictions.json').read_bytes())
    rows = info['results']
    match([r['query_id'] for r in rows] == [q['query_id'] for q in sample['queries']], name + ' coverage')
    match(all(s['state'] == 'issued' for s in info['status']), name + ' status')
    return rows


def check(folder, name):
    rows = rows_from_receipt(folder, name)
    first = rows[0]
    guide = {'single': SINGLE, 'library': LIBRARY, 'selective-response': SELECTIVE, 'reviewed': REVIEWED}[name]
    match(len(first['targets']) == len(guide) == 10, name + ' width')
    for rank, (t, expected) in enumerate(zip(first['targets'], guide), 1):
        evidence = t['evidence']
        match(t['rank'] == rank, name + ' rank')
        v = [t['accession']]
        if name in ('single', 'library'):
            v.extend([t['retrieval_score'], t['molecular_score'], t['ranking_score']])
        if name == 'selective-response':
            sel = evidence['selective']
            v.extend([sel['slot'], sel['risk'], t['selection_score'], t['response_margin']])
        if name == 'reviewed':
            v.extend(
                [
                    evidence[k]
                    for k in ('anchor_rank', 'independent_position', 'direct_historical_support', 'registered_in_2024')
                ]
            )
            match(t['retrieval_score'] is None and t['ranking_score'] is None, name + ' scores')
        match(len(v) == len(expected), name + ' columns')
        for a, b in zip(v, expected):
            matches(a, b, name + ' ' + str(rank))
    if name == 'library':
        match([r['targets'][0]['accession'] for r in rows] == FIRSTS, 'library first ranks')
        meta = first['evidence']
        match(meta['contributing_peers'] == 5 and meta['distinct_library_voters'] == 6, 'peer counts')
        matches(meta['peer_weight'], 0.85, 'peer weight')
    print(name, 'checked', len(rows), 'rows')


def placement_check(folder):
    """Recover the molecular normaliser in example-01 from the stored slot spacing."""
    single = rows_from_receipt(folder, 'single')[0]['targets']
    selected = rows_from_receipt(folder, 'selective-response')[0]['targets']
    joint = rows_from_receipt(folder, 'library')[0]['targets']
    ds = []
    for t in selected:
        sel = t['evidence']['selective']
        if sel['protected']:
            continue
        rank = sel['slot']
        # The original raw margin is indexed by slot, irrespective of who
        # occupies that slot after library voting.
        numerator = math.exp(t['selection_score'] + 1.6 * sel['risk'])
        ds.append(numerator / single[rank - 1]['molecular_score'])
    match(len(ds) == 7 and max(ds) - min(ds) < 2e-8, 'seven reconstructions')
    d = sum(ds) / len(ds)
    match(abs(d - 0.23398698) < 1e-8, 'molecular normalising sum')
    for t, z in [(single[0], -3.117872), (single[3], -5.031847), (joint[0], -5.711257)]:
        u = d * t['molecular_score']
        matches(math.log(u / (1 - u)), z, 'derived placement margin')
    print('Seven slot spacings and three derived placement margins checked')


def agreement_checks():
    base = ROOT / 'examples/research/agreement'
    single = rows_from_receipt(base, 'single')[0]['targets']
    joint_row = rows_from_receipt(base, 'library')[0]
    joint = joint_row['targets']
    selected = rows_from_receipt(base, 'selective-response')[0]['targets']
    for row, code, retr, mol, final in [
        (single[0], 'Q9Y5N1', 0.109874, 0.154654, 0.154654),
        (single[9], 'Q15858', 0.016332, 0.018856, 0.018856),
        (joint[0], 'Q15858', 0.016332, 0.018856, 0.222385),
    ]:
        match(row['accession'] == code, code)
        for field, score in [('retrieval_score', retr), ('molecular_score', mol), ('ranking_score', final)]:
            matches(row[field], score, code + ' ' + field)
    match(joint_row['evidence']['contributing_peers'] == 5, 'Agreement peer count')
    matches(joint_row['evidence']['peer_weight'], 0.85, 'Agreement peer weight')
    for row, code, margin in [(selected[0], 'Q15858', 0.271604), (selected[9], 'O60341', -0.830448)]:
        match(row['accession'] == code, code)
        matches(row['response_margin'], margin, code + ' margin')

    public = ROOT / 'research/phase22/evidence/response_voting'
    with (public / 'agreement.tsv').open(encoding='utf-8', newline='') as stream:
        entries = {x['layout']: x for x in csv.DictReader(stream, delimiter='\t')}
    for name, base_map, new_map, changes in [
        ('individual', 0.671951, 0.675034, [88, -31, 13, -32]),
        ('official', 0.710858, 0.716624, [107, -55, 61, -95]),
        ('hash512', 0.697426, 0.704307, [130, -56, 123, -79]),
        ('hash96', 0.684474, 0.690010, [124, -45, 83, -93]),
        ('near96', 0.694323, 0.700651, [140, -79, 59, -128]),
        ('spread96', 0.683730, 0.689298, [120, -50, 80, -87]),
    ]:
        row = entries[name]
        match([int(row[k]) for k in ('n', 'positive', 'mixed')] == [18323, 14631, 6119], name + ' denominators')
        matches(float(row['base']), base_map, name + ' kernel MAP')
        matches(float(row['map10']), new_map, name + ' Agreement MAP')
        match([int(row[k]) for k in ('active1', 'weak1', 'active10', 'weak10')] == changes, name + ' change')
    with (public / 'replay.tsv').open(encoding='utf-8', newline='') as stream:
        replay = list(csv.DictReader(stream, delimiter='\t'))
    match(len(replay) == 20 and sum(int(row['positions']) for row in replay) == 916150, 'replay positions')
    match(all(int(row[i]) == 0 for row in replay for i in ('independent', 'joint')), 'replay differences')
    print('Agreement examples, development changes and replay checked')


def bound_check():
    rows = rows_from_receipt(ROOT / 'examples/research/outputs', 'library')
    selected = [next((x for x in row['targets'] if x['accession'] == 'Q15858'), None) for row in rows]
    match(selected[5] is None, 'sixth speaker cutoff')
    p = [x['molecular_score'] for x in selected[:5]]
    for x, value in zip(p[1:], [0.017064, 0.814617, 0.008834, 0.008293]):
        matches(x, value, 'speaker molecular mass')
    t = rows[5]['evidence']['peer_weight']
    cap = rows[5]['targets'][9]['ranking_score'] / (1 - t)
    match(cap < 0.005899 and cap < p[1] and max(p[1], p[3], p[4]) == p[1], 'other speakers')
    w = rows[0]['evidence']['peer_weight']
    message = (selected[0]['ranking_score'] - (1 - w) * p[0]) / w
    bound = (message - p[1]) / (p[2] - p[1])
    matches(bound, 0.288851, 'speaker weight bound')
    matches(bound * p[2] / message, 0.950957, 'message fraction')
    print('Dominant donor lower bound checked')


def admission_checks():
    for name, folder in [('Kernel', 'outputs'), ('Agreement', 'agreement')]:
        rows = rows_from_receipt(ROOT / 'examples/research' / folder, 'library')
        trust, expected = ADMISSIONS[name]
        actual = [t for t in rows[4]['targets'] if not t['evidence']['kernel_offer']]
        weight = rows[4]['evidence']['peer_weight']
        matches(weight, trust, name + ' borrowed mass')
        match(len(actual) == len(expected), name + ' peer admissions')
        for x, (rank, code, retrieval, incoming, ranking) in zip(actual, expected):
            match(x['rank'] == rank and x['accession'] == code and x['molecular_score'] == 0.0, code + ' position')
            matches(x['retrieval_score'], retrieval, code + ' upstream')
            matches(x['ranking_score'], ranking, code + ' ranking')
            matches(x['ranking_score'] / weight, incoming, code + ' incoming')
    print('Six admissions outside the molecular offers checked')


def release_checks():
    """Check staging, timing and inventory facts against the published summaries."""
    report = json.loads((ROOT / 'docs/release-verification.json').read_bytes())
    agreement = report['agreement']
    match(report['version'] == '1.0.0rc1', 'research release')
    for name, digest in [
        ('engine.json', report['engine_sha256']),
        ('assets.json', report['assets_sha256']),
        ('experimental.py', agreement['audit']['source']),
        ('experimental.json', agreement['audit']['weights']),
    ]:
        artifact = ROOT / 'src/aigis/release' / name
        match(hashlib.sha256(artifact.read_bytes()).hexdigest() == digest, f'{name} digest')
    match(
        agreement['requests'] == 30
        and agreement['passed'] == 4
        and len(agreement['checks']) == 17
        and all(agreement['checks'].values()),
        'Agreement worker checks',
    )
    match(agreement['audit']['added'] == 23481724 and agreement['audit']['files'] == 299, 'Agreement assets')
    staging = report['http']
    expected = {
        'single': (1, 1, 0),
        'library': (6, 6, 0),
        'independent': (6, 6, 0),
        'independent-selective': (6, 6, 60),
        'selective-response': (6, 6, 60),
        'average': (6, 6, 0),
        'duplicates': (8, 8, 0),
        'blocked': (2, 1, 0),
        'reviewed': (1, 1, 0),
        'reviewed-selective': (1, 1, 5),
        'reviewed-joint': (6, 6, 39),
    }
    for key, values in expected.items():
        row = staging['tests'][key]
        match(row['ok'] and (row['submitted'], row['issued'], row['margins']) == values, key + ' staging')
        match(row['targets'] == 10 * row['issued'], key + ' issued target count')
    match(all(staging['controls'].values()), 'staging controls')
    audit = report['historical']['audit']
    match((audit['bytes'], audit['entries']) == (12456523070, 1128), 'combined inventory')
    for key, seconds in [('individual', 259.411), ('joint', 262.865)]:
        row = report['historical']['tests'][key]
        match(row['inputs'] == 6 and row['rows'] == 60 and row['seconds'] == seconds, key + ' historical example')
    cpu = report['cpu']
    match(
        cpu['restore']['verified'] and cpu['restore']['files'] == 275 and cpu['restore']['bytes'] == 4550376537,
        'CPU kernel recovery',
    )
    match(cpu['tests']['single']['seconds'] == 49.058 and cpu['tests']['library']['seconds'] == 51.731, 'CPU calls')
    warm = report['warm']
    match(warm['requests'] == 28 and warm['passed'] == 4, 'warm sessions')
    for key, times in [('single', [50.676, 7.633, 6.384]), ('library', [9.788, 7.849])]:
        observations = [a['seconds'] for a in warm['tests']['batch']['details'] if a['name'] == key]
        match(observations == times, key + ' warm observations')
    print('Published staging, historical example, inventory and CPU timings checked')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, nargs='?', default=ROOT / 'examples/research/outputs')
    opts = p.parse_args()
    for variant in ('single', 'library', 'selective-response', 'reviewed'):
        check(opts.folder, variant)
    placement_check(opts.folder)
    agreement_checks()
    admission_checks()
    bound_check()
    audit_trace()
    release_checks()
    audit_public_tables()
