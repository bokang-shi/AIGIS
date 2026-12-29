"""Recover the original-roster landmarks without importing any prediction arrays."""
from pathlib import Path
import csv
import hashlib
import io
import json
from argparse import ArgumentParser

SOURCE = Path(__file__).resolve()
PROJ = SOURCE.parents[1]
REPO = SOURCE.parents[3]
EVIDENCE = PROJ / 'evidence'
OUTPUT = EVIDENCE / 'trajectory'
NA = 'NA'


def rows(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def extract():
    data = []
    paths = {}

    def add(stage, mode, label, score, active, weak, source, hit=NA, recall=NA, status='development'):
        key = source.relative_to(REPO).as_posix()
        paths[key] = hashlib.sha256(source.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        assert mode in ('Independent', 'Joint')
        assert 0 < float(score) < 1
        data.append(dict(stage=stage, strategy=mode, method=label, map10=score, hit1=hit, recall10=recall,
                         active10=active, weak10=weak, queries=21856, positive=18164, status=status,
                         source=key))

    p = REPO / 'docs/pre-proteome-results.json'
    fixed = json.loads(p.read_bytes())['pooled']
    joint = fixed['Joint Prediction']['whole_fold']['matched']['balanced_display']
    for mode, panel, labels in (
            ('Independent', fixed['Independent Prediction'],
             [('adapted_reference', 'adapt_views', 'production reference'),
              ('selected_review', 'two-bank review', 'selected'),
              ('without_pairwise_leader', 'review without pairwise leader', 'sensitivity')]),
            ('Joint', joint, [('reference', 'whole fold balanced', 'comparison reference'),
                              ('review', 'whole fold review', 'selected')])):
        for name, label, selection in labels:
            r = panel[name]
            add('Pre-proteome', mode, label, r['map10'], r['active_entries'], r['weak_entries'], p,
                r['hit1'], r['recall10'], selection)

    p = REPO / 'research/phase18/RESULTS.md'
    for label, v, h, r, a, w in [('Highest pooled score', '.75829144', '.720876', '.856286', 19495, 7819),
                                 ('Balanced admission', '.75800309', '.720821', '.855137', 19460, 7529)]:
        assert f'| {label} | {v} | {h} | {r} | {a:,} / {w:,} |' in p.read_text(encoding='utf8')
        add('XVIII', 'Independent', label, v, a, w, p, h, r)
    p = REPO / 'research/phase19/README.md'
    for mode, label, value, a, w in [('Independent', 'registered_dominance', '.769205', 19564, 7879),
                                     ('Joint', 'previous_prefix', '.810010', 20222, 8543),
                                     ('Joint', 'old_union', '.810449', 20219, 8540)]:
        line, = [v for v in p.read_text(encoding='utf8').splitlines() if f'| {label} |' in v]
        assert value in line and f'| {a:,} | {w:,} |' in line
        add('XIX', mode, label, value, a, w, p)

    p = EVIDENCE / 'ranking/original.tsv'
    v = rows(p)
    for mode, prior, label in [('Independent', 'ind', 'combined'), ('Joint', 'joint', 'one_fourth')]:
        group = [r for r in v if r['reference'] == prior]
        active = {int(r['a10']) - int(r['net_a10']) for r in group}
        weak = {int(r['w10']) - int(r['net_w10']) for r in group}
        assert len(active) == len(weak) == 1
        r, = [x for x in group if x['method'] == label and x['scope'] == 'disjoint' and x['stage'] == 'leader_only']
        start = float(r['map10']) - float(r['delta'])
        expected = .771439 if mode == 'Independent' else .811315
        assert abs(start - expected) < .00000051
        add('XX', mode, 'original reference', f'{start:.10f}', active.pop(), weak.pop(), p)
        add('XXII', mode, 'initial ' + label, r['map10'], r['a10'], r['w10'], p, r['hit1'], r['recall10'])

    p = EVIDENCE / 'ranking_polar/frontier.tsv'
    for r in rows(p):
        mode = 'Independent' if r['slate'] in ('count','ind') else 'Joint'
        name = dict(count='historical counts', ind='balanced', joint='balanced', observed='historical survey')[r['slate']]
        assert int(r['net_a10']) == int(r['net_w10']) == 0
        add('XXII-2', mode, name, r['prior_map10'], r['a10'], r['w10'], p)
        add('XXII-2', mode, name + ' with local polarity', r['map10'], r['a10'], r['w10'], p,
            r['hit1'], r['recall10'], 'concentrated sensitivity')

    p = EVIDENCE / 'ranking_context/orders.tsv'
    v = [r for r in rows(p) if r['focus'] == 'True']
    assert len(v) == 12
    for k in ('old03', 'old04', 'top03', 'top04', 'ctrlF'):
        r, = [x for x in v if x['study'] == k]
        mode = 'Independent' if r['order'] == 'count' else 'Joint'
        assert int(r['a10_net']) == int(r['w10_net']) == int(r['switched']) == 0
        assert all(float(r['role' + str(i)]) > 0 for i in range(4))
        phase20, = [float(x['map10']) for x in data if x['stage'] == 'XX' and x['strategy'] == mode]
        assert abs(float(r['map10']) - phase20 - float(r['phase20_delta'])) < 4.e-10
        add('XXII-2', mode, k + ' ' + r['policy'], r['map10'], r['a10'], r['w10'], p, r['hit1'],
            r['recall10'], 'ordering with polarity' if r['polar']=='True' else 'ordering without polarity')
    return data, paths


def main(write=False):
    data, sources = extract()
    buff = io.StringIO()
    t = csv.DictWriter(buff, fieldnames=list(data[0]), delimiter='\t', lineterminator='\n')
    t.writeheader()
    t.writerows(data)
    payload = buff.getvalue()
    card = dict(source=sources, table=hashlib.sha256(payload.encode()).hexdigest(), rows=len(data),
                independent_evaluation=False, distinct_source_for_phase_21=False)
    if write:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    for key, text in [('original.tsv', payload), ('sources.json', json.dumps(card, indent=2, sort_keys=True)+'\n')]:
        dest = OUTPUT / key
        if write:
            dest.write_bytes(text.encode())
        assert dest.read_text(encoding='utf8') == text
    print('Verified', len(data), 'landmarks from', len(sources), 'source files')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--write', action='store_true')
    main(p.parse_args().write)
