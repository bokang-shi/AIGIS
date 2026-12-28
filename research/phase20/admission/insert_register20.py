"""Prepare an immutable index of earlier candidate and role contracts.
Metadata only. Bulk arrays are independently verified at consumption.
"""
import json
from pathlib import Path
from itertools import product
import admit20 as c
REGISTRY='ddf9503680b621244e91bb0ed3f8138be1069b71701546e3eab65bc3383f4cee'
BUILDER='fb51a2298811339879f24d726966d1068f4093c30450a05c9da32ed05a7a41d0'
def main():
    assert not c.REMOTE
    z=c.HERE.parents[1]/'phase19_2026-12-26'/'independent'
    c.pin(z/'receiver_build19.py',BUILDER)
    source=z/'evidence/receiver'
    index=c.note(source/'built.json',REGISTRY)
    assert index['config']['code']==BUILDER
    rows={};links={}
    for k,g in product(range(4),repeat=2):
        name=f'fold{k}_recv{g}';key=index['completed'][f'{k}_{g}']
        t=c.note(source/f'{name}.json',key);h=t['inputs'];p=t['proof']
        omit=sorted({k,g})
        assert h['code']==BUILDER and (k,g)==(h['k'],h['g'])
        assert h['omitted']==omit and h['donors']==sorted(set(range(4))-set(omit))
        assert not p['held_outcomes_used']and not p['group_overlap']
        rows[name]=dict(card=key,omitted=omit,sha=t['archive'])
        tag='omit'+''.join(map(str,omit))
        if tag in links:continue
        w=z/'evidence/witness/teachers'/(tag+'.json')
        card=c.sha(w);d=c.note(w,card)
        assert d['exclude']==omit and not d['output_outcome_reads']
        links[tag]=dict(card=card,omitted=omit,sha=d['forecast']['pred'])
    assert len(rows)==16 and len(links)==10
    report=dict(registry=REGISTRY,code=BUILDER,columns=['safe','groups','folds'],
                selected={k:index[k]for k in ('safe','groups','folds')},panels=rows,
                teachers=links,documented_outcomes_read=0)
    output=c.HERE/'insert_priors.json'
    payload=json.dumps(report,indent=1,sort_keys=True)+'\n'
    if output.exists():assert payload==output.read_text('utf8')
    else:output.write_text(payload,'utf8',newline='\n')
    print(c.sha(output),len(payload))
if __name__=='__main__':main()
