"""Project complete, independently generated chemical fields onto requests.

Use the fixed 396-receptor axis for every query-scale statistic. Do not use
which other receptors were tested on any supplied compound.
"""
import os,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import load,log,save,note,signed,sha,HOME,SCR,THREADS
RAW=Path(os.environ['XIX'])/'inputs/choiceBCP'
BASE=HOME/'results/choice'
TEMP=SCR.parent/'choice'
AXES='e65e86b085fcc709dc24f173d8996ebacffd987bed9db28c02ca5f5d9c13694f'
REQUESTS='e6a57cb96fc3d2613d9fdf2206d760f6b7b465eb94972fcf947e3e8fbe9e16cf'
PREVIOUS='d1719ed14e63094cd3baf23f11e682d3596751573bde2868d10b0483cd0434f1'
def prepare():
    obs=load(RAW/'source.npz',REQUESTS,['sample','ep','left','right','margin_ordinary','prior','pool_contrast_standard_addition'])
    axes=load(RAW/'shape19.npz',AXES,['q','t'])
    q,t=axes['q'],axes['t']
    assert len(t)==396 and len(q)==1329 and np.all(np.diff(t)>0)and np.all(np.diff(q)>0)
    i=np.searchsorted(q,obs['sample'])
    j,k=[np.searchsorted(t,obs[a])for a in ('left','right')]
    for a,b in [(q[i],obs['sample']),(t[j],obs['left']),(t[k],obs['right'])]:
        np.testing.assert_array_equal(a,b)
    assert np.isin(obs['ep'],(0,1)).all()and len(i)==84842
    index=(i,j,k,obs['ep'].astype('i8'))
    return q,t,index,dict(ordinary=obs['margin_ordinary'],BCP=obs['prior'],exposure=obs['pool_contrast_standard_addition'])
def votes(x,address):
    i,j,k,e=address
    assert x.shape[1:]==(1329,396)and x.shape[0] in (1,2)
    if x.shape[0]==1:e=np.zeros_like(e)
    x=x.astype('f')
    scale=x.std(2,keepdims=True)
    z=((x-x.mean(2,keepdims=True))/np.maximum(scale,1.e-5)).clip(-6,6)
    return z[e,i,j]-z[e,i,k]
def project(series,key,address,seal):
    q,t,idx,_=address
    path=BASE/series/(key+'.json')
    stamp=sha(path)
    record=signed(path,stamp)
    assert record['source']==seal and record['key']==key and not record['labels']
    assert record['axis']==AXES and record['input']==PREVIOUS
    binary=TEMP/series/(key+'.npz')
    assert sha(binary)==record['packet']
    out={}
    with np.load(binary,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['targets'],t)
        np.testing.assert_array_equal(f['query'],q)
        for name in record['fields']:out[name]=votes(f[name],idx)
    assert len(out)==len(record['fields'])
    return key,out,stamp
def proposals(inputs,reference):
    keys=list(inputs)
    fields=sorted(inputs[keys[0]])
    assert all(set(v)==set(fields)for v in inputs.values())
    raw={k:np.mean([v[k]for v in inputs.values()],0) for k in fields}
    group={'pre':keys}
    for prefix in ['select','relative','p3']:
        tags=[k for k in keys if k.startswith(prefix)]
        if tags and tags!=keys:group[prefix]=tags
    def recipes(scores):
        mean=lambda names:np.mean([scores[n] for n in names],axis=0)
        for part in ['early','late']:
            yield part+'_local',mean([part+'_'+v+'_'+k for v in ['mild','steep','nearest']
                for k in ['joint','conservative','relative','vote','relative_all']])
            yield part+'_permuted',mean([part+'_permuted_'+v+'_'+k for v in ['mild','steep','nearest']
                for k in ['joint','conservative','relative','vote','relative_all']])
            yield part+'_global',mean([part+'_'+v+'_'+k for v in ['angular','white','ridge']
                for k in ['contrast','angle','choice','joint','likelihood']])
        yield 'innovation',mean(['logit_'+name for name in ['loose','medium','sharp','loosez','mediumz','sharpz']])
        yield 'logit',mean(['logit_z','logit_raw','logit_center'])
    base=reference['ordinary']
    yield 'base',base
    for label,ids in group.items():
        s=raw if ids==keys else {k:np.mean([inputs[r][k] for r in ids],0)for k in fields}
        agg=dict(recipes(s))
        both=lambda k:(agg['early_'+k]+agg['late_'+k])*.5
        agg['correction']=.45*both('local')+.35*both('global')+.20*agg['innovation']
        agg['placebo']=.45*both('permuted')+.35*both('global')+.20*agg['innovation']
        for suffix,margin in agg.items():
            name=label+'__'+suffix
            yield name,margin
            for c in (.12,.35,.72):
                yield name+'__join'+str(c),base+c*margin
            for k in ('BCP','exposure'):
                yield name+'__'+k,reference[k]+.22*margin
    for k,margin in raw.items():
        yield 'component__'+k,margin
        if 'permuted' not in k:
            for c in (.13,.36):yield 'component__'+k+'__join'+str(c),base+c*margin
    for key,table in inputs.items():
        for tag,margin in recipes(table):
            yield 'individual__'+key+'__'+tag,margin
def run(series,keylist,dest,seal):
    keys=keylist.split(',')
    assert len(set(keys))==len(keys)
    address=prepare();out=BASE/dest
    assert not (out/'issued.json').exists()
    inputs={};proofs={}
    with ThreadPoolExecutor(max_workers=min(5,THREADS,len(keys)))as pool:
        for k,v,h in pool.map(lambda key:project(series,key,address,seal),keys):
            inputs[k]=v;proofs[k]=h
            log('PROJECTED',k,len(v))
    fields=dict(proposals(inputs,address[-1]))
    assert all(len(v)==84842 and np.isfinite(v).all()for v in fields.values())
    names=np.asarray(sorted(fields))
    frame=np.stack([fields[k] for k in names])
    packet=save(TEMP/dest/'issued.npz',names=names,score=frame)
    sig=note(out/'issued.json',dict(fields=len(frame),shape=list(frame.shape),queries=len(address[0]),
       inputs=proofs,prior=series,forecasts=packet,labels=False,code=sha(__file__),network=seal,requests=REQUESTS,axes=AXES))
    log('ISSUED',sig,len(frame))
if __name__=='__main__':run(*sys.argv[1:])
