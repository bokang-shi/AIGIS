"""Verify the support-by-distance table against both of its margins."""
import json
from verify_common20 import pin, equal, HERE, ROOT, table
from verify_distance20 import STAMP, check as distance

SOURCE = 'c95fbc661fc93934b89c715d420b111fc6cfc667875379ef8d9e00a0809840a3'


def check():
    distance()
    history = json.loads(pin(ROOT/'axis_history_summary.json',STAMP))
    evidence = json.loads(pin(ROOT/'axis_cross_summary.json',SOURCE))
    assert evidence['source']==STAMP and evidence['history']==history['computed']
    assert evidence['queries']==18323 and evidence['events']==31224 and not evidence['training']
    pin(HERE/'chemical_cross20.py',evidence['script'])
    original = table('history_events',history['aggregate'])
    joint = table('cross_bands',evidence['table'])
    assert len(joint)==80==evidence['rows']
    groups = {(r['method'],r['reference'],r['case']) for r in joint}
    assert len(groups)==10
    for key in groups:
        match = lambda r:(r['method'],r['reference'],r['case'])==key
        before = [r for r in original if match(r)]
        data = [r for r in joint if match(r)]
        assert len({(r['support'],r['zone']) for r in data})==8
        for r in data:
            assert float(r['low'])<=float(r['mean'])<=float(r['high'])
            for lab in ('active','weak'):
                assert 0 <= int(r[lab+'_targets']) <= int(r[lab])
                for rank in ('first','ten'):
                    field = lab+'_'+rank+'_'
                    change = int(r[field+'net'])
                    assert int(r[field+'before'])+change==int(r[field+'after'])
                    assert int(r[field+'lowest_without_target'])<=change<=int(r[field+'highest_without_target'])
        spans = [(before,data)]
        for level in ['1-19','20-99','100-499','500+']:
            spans.append(([r for r in before if r['slice']==level],[r for r in data if r['support']==level]))
        spans[0]=([r for r in before if r['section']=='all'],data)
        for zone in ['far','closer']:
            spans.append(([r for r in before if r['section']=='nearest' and
                           (r['slice']=='<0.30')==(zone=='far')],[r for r in data if r['zone']==zone]))
        for earlier,revised in spans:
            assert earlier and revised
            equal(sum(float(v['mean']) for v in earlier),sum(float(v['mean']) for v in revised))
            for status in ['active','weak']:
                equal(sum(int(v[status+'_events'])for v in earlier),sum(int(v[status])for v in revised))
                for rank in ['first','ten']:
                    for when in ['before','after']:
                        name=status+'_'+rank+'_'+when
                        equal(sum(int(v[name])for v in earlier),sum(int(v[name])for v in revised))
    print('Verified both marginal tables against all 80 joint strata.')


if __name__=='__main__':
    check()
