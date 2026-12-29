"""Read sealed historical two-receptor opinions with the original six-arm weighting."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import os,sys,time,json
from threadpoolctl import threadpool_limits
from latent_issue22 import BASE,TEMP,REQUESTS,AXES,sha,signed,load,log,save,note,THREADS
from six19 import load as screen,totals,source_controls,DESC
from review19 import KEYS,contrast,view,table
PRIMARY='same__pool__context__join0.38'

def readout(dest,source):
    root=BASE/dest
    issued=root/'issued.json'
    proof=sha(issued)
    m=signed(issued,proof)
    assert m['code']==source and not m['labels'] and m['axes']==AXES and m['requests']==DESC==REQUESTS
    data=load(TEMP/dest/'issued.npz',m['forecasts'])
    assert len(data['names'])==len(set(data['names']))==m['fields']
    scores=dict(zip(data['names'].tolist(),data['score']))
    d=screen()
    ref=source_controls(d)
    np.testing.assert_array_equal(scores.pop('base'),ref['ordinary'])
    assert abs(totals(d,ref['ordinary'])[0]-.808551307)<1.e-7
    all_names={**ref,**scores}
    arms={j:view(d,{'ordinary':ref['ordinary']},d.doc==j)[1] for j in range(1,7)}
    def evaluate(key):
        x=all_names[key]
        return [dict(method=key,**dict(zip(KEYS,totals(d,x))))]+[
           dict(method=key,arm=k,**dict(zip(KEYS,totals(s,x))))for k,s in arms.items()]
    summary=[];strata=[]
    with ThreadPoolExecutor(max_workers=min(12,THREADS))as pool:
        for packet in pool.map(evaluate,all_names):
            summary.append(packet[0]);strata+=packet[1:]
    eligible=[r for r in summary if r['method']in scores]
    keep=[PRIMARY,'same__pool__permuted__join0.38','same__pool__switch__join0.38','other__pool__context__join0.38',
          'same__fingerprint__context__join0.38','same__hidden__context__join0.38','same__pool__interaction__join0.38']
    for criterion in KEYS:
        leaders=sorted(eligible,key=lambda r:-r[criterion])
        log('TOP',criterion,leaders[0])
        keep.extend(row['method']for row in leaders[:4])
        keep.append(next(r['method']for r in leaders if '__join' not in r['method'] and
                         not r['method'].endswith(('__BCP','__exposure'))))
    keep=list(dict.fromkeys(keep))
    pairs=[(k,r)for k in keep for r in ('ordinary','BCP','BCP_exposure','PPB3','PPB4')]
    pairs += [(PRIMARY,'same__pool__permuted__join0.38'),(PRIMARY,'same__pool__interaction__join0.38'),
              (PRIMARY,'other__pool__context__join0.38'),('same__hidden__context__join0.38','same__fingerprint__context__join0.38')]
    def contrast_pair(pair):
        k,r=pair
        return [dict(method=k,**v)for v in contrast(d,all_names[k],all_names[r],r)]
    with ThreadPoolExecutor(max_workers=min(12,THREADS))as pool:
        paired=[r for group in pool.map(contrast_pair,pairs)for r in group]
    for rows in [summary,strata]:
        for rec in rows:
            assert all(np.isfinite(rec[k]) for k in KEYS)
    support=load(root/'support.npz',m['support'])
    n=support['same__disagreements'];minor=support['same__minority']
    bins=[]
    for name,ok in [('unseen',n==0),('single',n==1),('moderate',(n>=2)&(n<10)),('common',n>=10),
                    ('both',minor>=2),('one_direction',(n>0)&(minor==0))]:
        idx=d.i[ok[d.i]]
        if not len(idx):continue
        for k in ['ordinary','BCP','PPB3','PPB4']+keep:
            y=d.label[idx]*all_names[k][idx]
            trial=(y>0)+.5*(y==0)
            bins.append(dict(bin=name,method=k,choices=len(idx),queries=len(np.unique(d.sample[idx])),
                             screens=len(np.unique(d.doc[idx])),macro_weight=float(d.w[ok[d.i]].sum()),
                             choice=float(trial.mean()),weighted=float(np.average(trial,weights=d.w[ok[d.i]]))))
    files={}
    for k,records in [('summary',summary),('arms',strata),('paired',paired),('bins',bins)]:
        p=root/(k+'.tsv');table(p,records);files[k]=sha(p)
    final=save(root/'shortlist.npz',names=np.array(keep),scores=np.stack([scores[k]for k in keep]))
    h=note(root/'verified.json',dict(tables=files,issuer=m['code'],reader=sha(__file__),prior=m['network'],
          issued=proof,kept=keep,archive=final,primary=PRIMARY,tests=len(eligible),inputs=m['inputs'],requests=REQUESTS))
    log('SEALED',h,next(r for r in eligible if r['method']==PRIMARY))
if __name__=='__main__':
    with threadpool_limits(1):readout(*sys.argv[1:])
