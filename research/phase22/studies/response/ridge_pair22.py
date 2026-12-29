"""Compare regularised potency with historical averaging on the same cells."""
from grade22 import HERE, ROOT, old, ev, np, setup, build, json, csv
from tempfile import TemporaryDirectory
from pathlib import Path
import sys


def main(dest,left,right,original):
    d=ROOT/dest
    d.mkdir(exist_ok=False,parents=True)
    models,prior,receipts=setup([left,right])
    p=ROOT/original
    seal=json.loads((p/'signed.json').read_bytes())
    assert seal['sources']==receipts
    assert seal['files']['absolute.tsv']==old.sha(p/'absolute.tsv')
    with (p/'absolute.tsv').open() as f:
        scores={(r['task'],r['method']):float(r['auc'])for r in csv.DictReader(f,delimiter='\t')}
    a,q,olddata,ext=old.load_inputs()
    ix=a['i'],a['j']
    with np.load(HERE/'grade_cells.npz')as z:
        assert np.array_equal(z['i'],ix[0]) and np.array_equal(z['j'],ix[1])
    src=build(models,prior,ix)
    terms={k:x[ix] for k,x in olddata.items() if k in ('aigis_D','ppb3_refit','caster')}
    spec=[]
    for e in ('Mix','Ki','Kd','IC50'):
        for power in ('1','2'):
            for arm in ('tree','screen'):
                key=arm+'_ridge'+power
                spec.append((key+'Amount'+e,key+'Mean'+e))
    for i,j in spec:
        terms[i]=src[i];terms[j]=src[j]
    _,_,memo=ev.diag.run(a,terms,dict(aigis_D=.7689383693,ppb3_refit=.7625975393))
    rows=[]
    for endpoint,v in memo.items():
        g=v['g']
        den=v['n']
        points={m:t/(2.*den)for m,t in zip(v['keys'],v['successes'].T)}
        for i,j in spec:
            x=points[i];y=points[j]
            for key,vector in ((i,x),(j,y)):
                assert abs(vector.mean()-scores[endpoint,key])<1.e-10
            delta=x-y
            b=ev.diag.error(delta,g)
            rows.append(dict(panel=endpoint,estimate=i,smoother=j,count=len(x),clusters=len(np.unique(g)),
                            new=x.mean(),old=y.mean(),change=delta.mean(),low=delta.mean()-b,high=delta.mean()+b,
                            up=(delta>1.e-12).sum(),down=(delta< -1.e-12).sum()))
            if endpoint in ('protein_mixed','protein_different_scaffold','query_mixed')and i.endswith('ridge1AmountMix'):
                print(endpoint,i,delta.mean(),delta.mean()-b,delta.mean()+b)
    sig=ev.export(d,'paired',rows)
    proof=dict(inputs=receipts,parent=old.sha(p/'signed.json'),code=old.sha(Path(__file__)),tables={'paired':sig})
    (d/'verified.json').write_text(json.dumps(proof,indent=1,sort_keys=True)+'\n',encoding='utf8')
    print(len(rows),old.sha(d/'verified.json'))


if __name__=='__main__':
    assert __debug__
    main(*sys.argv[1:])
