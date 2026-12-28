"""Check additive MAP contributions, raw counts and shared-offer comparisons."""
import json
from verify_common20 import check as prior, pin, equal, HERE, ROOT, COMMON, index, table

STAMP = '92602fd12beffe4708afe889cdad235d66fa9fa7852013220ff489cde63dcc0d'


def check():
    prior()
    data = json.loads(pin(ROOT/'axis_history_summary.json', STAMP))
    c = json.loads(pin(ROOT/'axis_common_summary.json', COMMON))
    assert data['comparisons'] == COMMON and data['source'] == c['original'] and data['score'] == c['previous']
    assert data['exploratory'] and not data['fit']
    assert data['positives'] == 14631 and data['late'] == 18323 and data['events'] == 31224
    assert data['all_cells'] == 37401 and data['remote_all'] == 5266 and data['distance_checks'] == 160
    pin(HERE/'chemical_distance20.py',data['script'])
    history = HERE.parent/'biology'
    for file, name in [('attribution20.py','attribution'),('closest20.cpp','closest')]:
        if (history/file).exists():
            pin(history/file,data[name])
    events = table('history_events',data['aggregate'])
    cols = ('method','reference','kind')
    by_role = index(table('common_summary_rows',c['tables']['summary_rows']),cols+('side',))
    paired = index(table('common_decomposition',c['tables']['decomposition']),cols+('metric',))
    assert len(events) == data['lines'] == 90
    groups = {(row['method'],row['reference'],row['case']) for row in events}
    assert len(groups) == 10
    for key in groups:
        subset = [r for r in events if (r['method'],r['reference'],r['case']) == key]
        assert len(subset) == 9 and key[2] in ('full','common') and not key[0].endswith('96')
        control = next(r for r in subset if r['section']=='all')
        interval = paired[key+('ap',)]
        for k in ('mean','groups','low','high','minimum_omission','maximum_omission'):
            equal(control[k],interval[k])
        for side in ('after','before'):
            baseline = by_role[key+(side,)]
            equal(control['ap_'+side],baseline['map10'])
            for label in ('active','weak'):
                equal(control[label+'_events'],baseline['reported_'+label])
                for rank, count in (('first',1),('ten',10)):
                    equal(control[f'{label}_{rank}_{side}'],baseline[label+str(count)])
        for kind in ('nearest','donors'):
            rows = [v for v in subset if v['section']==kind]
            assert len(rows) == len({r['slice'] for r in rows}) == 4
            for field in control:
                if field.startswith(('active_', 'weak_', 'ap_')) or field=='mean':
                    equal(sum(float(r[field]) for r in rows),control[field])
            if kind=='nearest':
                q = next(v for v in rows if v['slice']=='<0.30')
                assert int(q['active_events']) == 4263 and int(q['weak_events']) == 5274
        for row in subset:
            equal(float(row['ap_after'])-float(row['ap_before']),row['mean'])
            assert float(row['low']) <= float(row['mean']) <= float(row['high'])
            for label in ('active','weak'):
                for rank in ('first','ten'):
                    a,b,came,went = [int(row[f'{label}_{rank}_{v}']) for v in ('after','before','entered','lost')]
                    assert a-b == came-went and max(a,b)<=int(row[label+'_events'])
                    assert 0 <= came <= a and 0 <= went <= b
    print('Reconciled 90 rows of similarity and support contributions to MAP and measured returns.')


if __name__=='__main__':
    check()
