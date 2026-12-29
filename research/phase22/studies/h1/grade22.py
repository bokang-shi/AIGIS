"""Retrospective H1 outcomes, evaluated on sealed orders only."""
import os
import json
import sys
import hashlib
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import endpoint19 as e

SOURCE = Path(os.environ['XX'])/'competition/response_a'
OUT = Path(os.environ['XXII'])/'results/h1'


def load(tag):
    dest = OUT/tag
    card = dest/'order.json'
    rec = json.loads(card.read_bytes())
    assert rec['sha']==e.sha(dest/'order.npz') and not rec['outcomes']
    assert e.sha(SOURCE/'public.npz')==rec['pins']['public.npz']
    with np.load(SOURCE/'public.npz') as x:
        names = x['names'].tolist()
        stacks = x['order']
        allowed = x['allowed']
    earlier = {k:stacks[:,names.index(k)] for k in ('risk14','risk9','XIX_measured','XIX_stringent','balanced','XIX_recovery')}
    new = {}
    with np.load(dest/'order.npz') as x:
        for method in rec['rules']:
            base = rec['base'] if isinstance(rec['base'],str) else rec['base'][method]
            z = stacks[:,names.index(base)].copy()
            z[x[method+'__rows']] = x[method]
            assert (z>=0).all() and allowed[z].all() and (np.diff(np.sort(z,axis=1))>0).all()
            new[method] = z
    return earlier, new, card


def paired(v,groups,sc):
    se, lo, hi = e.bygroup(v, groups)
    second,_,_ = e.bygroup(v,sc)
    return dict(delta=v.mean(),lo=v.mean()-1.96*se,hi=v.mean()+1.96*se,
                scaffold_lo=v.mean()-1.96*second,scaffold_hi=v.mean()+1.96*second,
                omit_min=lo,omit_max=hi,improve=int((v>1.e-10).sum()),loss=int((v< -1.e-10).sum()))


def main():
    tag = sys.argv[1]
    dest = OUT/tag
    earlier, new, card = load(tag)
    print('SIGNED', e.sha(card), flush=True)
    registered, data, sc, truth, files = e.load()
    assert files == json.loads((e.O/'verified.json').read_text())['data']
    for key in earlier:
        if key in registered:
            np.testing.assert_array_equal(earlier[key], registered[key])
    count = np.bincount(truth//e.T, minlength=107869)
    sel = count>0
    assert sel.sum()==80526 and len(truth)==109324
    frame = data.reset_index(drop=True)
    frame['ix'] = np.arange(len(frame))
    q,t = frame.q.to_numpy(), frame.t.to_numpy()
    comparators = {k:registered[k] for k in ('ppb3_mean','ppb3_max','ppb4_max','conplex')}
    methods = {**earlier, **comparators, **new}
    ranks, metrics = {}, []
    base = np.arange(len(count))[:,None]*e.T
    for key, order in methods.items():
        hit = order[q]==t[:,None]
        ranks[key] = np.where(order[q,0]<0, -1, hit.any(1)*(10-hit.argmax(1)))
        assert (order[sel,0]>=0).all()
        h = np.isin(base+order, truth) & (order>=0)
        ap = (h*h.cumsum(1)/np.arange(1.,11.)).sum(1)[sel]/count[sel]
        metrics.append(dict(method=key, positive=int(sel.sum()), found=h.sum(),
                map10=ap.mean(), hit1=h[sel,0].mean(), recall=(h.sum(1)[sel]/count[sel]).mean(),
                changed=int(np.sum((order != earlier['risk14']).any(1)))))
    rows, studies, comparisons = [],[],[]
    for endpoint,metric,units,n,values in e.units(frame, ranks):
        g = units.doc.to_numpy()
        sub = sc[units.q.to_numpy()]
        for key,x in values.items():
            avg = pd.Series(x).groupby(g).mean()
            rec = dict(endpoint=endpoint, metric=metric, method=key, n=len(x), comparisons=n,
                       documents=len(avg), scaffolds=len(np.unique(sub)), value=x.mean(),
                       total=x.sum(), equal_paper=avg.mean())
            rows.append(rec)
            if endpoint=='Kd':
                for doc,val in avg.items():
                    studies.append(dict(endpoint=endpoint,method=key,metric=metric,study=doc,
                                         n=(g==doc).sum(),value=val))
            if key not in new and key!='risk14':
                continue
            sign = -1. if metric=='weak_returned' else 1.
            for ref in ('risk14','ppb3_mean','ppb3_max','ppb4_max','conplex'):
                if ref not in values or ref==key:
                    continue
                rel = values[ref]
                comparisons.append(dict(**rec, opponent=ref, baseline=rel.mean(), **paired(sign*(x-rel),g,sub)))
    summary = pd.DataFrame(rows)
    s = summary[summary.endpoint=='Kd'].pivot(index='method',columns='metric',values='value')
    overall = summary[summary.endpoint=='all'].pivot(index='method',columns='metric',values='value')
    full = pd.DataFrame(metrics).set_index('method')
    x = pd.concat([s,overall.add_prefix('all_'),full[['map10','hit1','found','changed']]],axis=1)
    assert abs(x.at['risk14','weak_returned']-50/180) < 1.e-8
    assert abs(x.at['risk14','preference']-.3708949) < 1.e-5
    print(x.sort_values('preference',ascending=False).round(5).to_string())
    tables = {}
    for name,r in [('paired', comparisons),('cohort',rows),('overall',metrics),('studies',studies),
                   ('summary',x.reset_index().to_dict('records'))]:
        file = dest/(name+'.tsv')
        e.table(file,r)
        tables[file.name] = e.sha(file)
    (dest/'signed.json').write_text(json.dumps(dict(tables=tables, prior=e.sha(card),
                            driver=e.sha(Path(__file__)), retrospective=True), indent=2)+'\n')


if __name__ == '__main__':
    main()
