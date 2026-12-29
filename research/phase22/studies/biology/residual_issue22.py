"""Certify the held positions and emit corrected lists before measurement access."""
from pathlib import Path
import sys,os,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
import residual22 as f
from residual22 import (BASE,MODELS,THREADS,ORDERS,PLAN,TASK,SETS,SEEDS,TAKE,
                        sha,signed,note,log,load,save,seal,roster)
ACTIVE=tuple(SETS)+('mix',)
def packet(unit,mode,k,j):
    folder=BASE/unit/mode/f'role{k}'
    p=folder/'issued.json'
    rec=signed(p,sha(p))
    assert rec['code']==sha(f.__file__) and rec['task']==sha(TASK) and rec['plan']==sha(PLAN)
    assert rec['source']['prior']==ORDERS and not rec['labels']
    part=folder/f'part{j}'
    proof=rec['parts'][str(j)]
    entry=signed(part/'issued.json',proof);cfg=entry['setup']
    assert cfg['role']==k and cfg['part']==j and cfg['mode']==mode and not cfg['held_labels']
    assert cfg['overlap']==0 and cfg['source']==rec['code'] and cfg['inputs']==rec['source']
    assert cfg['plan']==rec['plan'] and cfg['task']==rec['task']
    d=load(part/'forecasts.npz',entry['issued'])
    q=d.pop('idx');ids=d.pop('ids');base=d.pop('prior')
    assert seal(q)==cfg['held'] and len(q)==cfg['receiving'] and base.shape==(10,4)
    assert all(np.isfinite(x).all() for x in d.values())and np.isfinite(base).all()
    assert set(d)==set(entry['models'])=={f'{key}_{s}'for key in SETS for s in SEEDS}
    for name,v in entry['models'].items():
        m=signed(part/(name+'.json'),v['receipt'])
        assert m['setup']==cfg and len(v['curve'])==TAKE[-1]
        assert m['model']==v['model']==sha(MODELS/unit/mode/f'role{k}'/f'part{j}'/(name+'.pt'))
    return k,j,q,ids,base,d,proof

def choices(v,base):
    # v = seed x epoch x query x position x output. The neutral projection
    # preserves the incumbent order. A one-unit correction is on the logit scale.
    n=len(base);rank=np.arange(1,11,dtype='f')
    position=-1.20*np.log(rank)-.045*(rank-1.)
    default=np.broadcast_to(position,(n,10))
    def revise(score,anchor):
        idx=np.argsort(-score[:,anchor:],axis=1,kind='stable')
        result=np.tile(np.arange(10,dtype='u1'),(n,1))
        result[:,anchor:]=idx+anchor
        return result
    def signals(x,shrink=.60):
        a,w,s,t=x.transpose(2,0,1)
        prior_a,prior_w,prior_s,_=base.transpose(2,0,1)
        assessed=.53*a+.47*t
        offset=.5*(prior_a-prior_a[:,:1])+.5*position[None]
        return dict(blend=default+shrink*assessed,
            odds=offset+shrink*assessed,
            sign=default+shrink*(.48*assessed+.52*s),
            activity=default+shrink*a,order=default+shrink*t,
            preference=default+shrink*(assessed+.15*s-.22*w),
            protected=default+shrink*(assessed+.25*(s+prior_s)-.5*expit(w+prior_w)))
    mean=v.mean((0,1))
    yield 'primary',revise(signals(mean)['blend'],1)
    for k in range(len(TAKE)):
        yield 'pass'+str(TAKE[k]),revise(signals(v[:,k].mean(0))['blend'],1)
    for k in range(len(SEEDS)):
        yield 'start'+str(k),revise(signals(v[k].mean(0))['blend'],1)
    for alpha in (.2,.4,.75,1.):
        for name,value in signals(mean,alpha).items():
            for keep in (0,1,3):
                yield f'{name}_{keep}_{round(100*alpha)}',revise(value,keep)
    post=v.mean(1)
    pres=np.stack([signals(x)['blend']for x in post])
    for level in (.0,.4,1.):
        lower=pres.mean(0)-level*pres.std(0)
        for keep in [0,1]:yield f'lower_{keep}_{round(level*10)}',revise(lower,keep)
def run(unit,trained,mode):
    z,_=roster();n=len(z['q'])
    dest=BASE/unit;dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/(mode+'.json')).exists()
    priors=np.full((n,10,4),np.nan,'f')
    bank={key:np.empty((len(SEEDS),len(TAKE),n,10,4),'f')for key in SETS}
    proof={}
    def grab(i):return packet(trained,mode,i//4,i%4)
    with ThreadPoolExecutor(max_workers=min(THREADS,12)) as pool:
        for k,j,q,ids,base,d,h in pool.map(grab,range(16)):
            pos=np.searchsorted(z['q'],q)
            np.testing.assert_array_equal(z['q'][pos],q)
            np.testing.assert_array_equal(z['target'][pos,int(mode=='joint')],ids)
            assert (z['fold'][pos]==k).all() and np.isnan(priors[pos]).all()
            priors[pos]=base;proof[f'{k}_{j}']=h
            for name in SETS:
                for index,seed in enumerate(SEEDS):
                    bank[name][index][:,pos,:,:]=d[f'{name}_{seed}']
    assert np.isfinite(priors).all() and len(proof)==16
    bank['mix']=.50*bank['aligned']+.25*bank['direct']+.25*bank['separate']
    def issue(k):
        assert np.isfinite(bank[k]).all()
        out={}
        for name,v in choices(bank[k],priors):
            assert np.array_equal(np.sort(v,axis=1),np.broadcast_to(np.arange(10),(n,10)))
            if name in ('primary','pass24'):assert (v[:,0]==0).all()
            out[k+'__'+name]=v
        return out
    estimates={}
    with ThreadPoolExecutor(max_workers=min(THREADS,5))as pool:
        for x in pool.map(issue,ACTIVE):estimates.update(x)
    sig=save(dest/(mode+'.npz'),q=z['q'],**estimates)
    h=note(dest/(mode+'.json'),dict(code=sha(__file__),fit=sha(f.__file__),task=sha(TASK),plan=sha(PLAN),
            positions=ORDERS,role=proof,issued=sig,proposals=len(estimates),mode=mode,labels=False))
    log('ISSUED',mode,h,len(estimates))
if __name__=='__main__':run(*sys.argv[1:3],('ind','joint')[int(sys.argv[3])-1])
