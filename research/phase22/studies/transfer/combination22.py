"""Fuse archived and all-risk nominations and price the tenth slot using 2020 alone."""
import os,json,sys,time
from pathlib import Path
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from risk22 import ROOT,SCR,HISTORY,THREADS,sha,read,receipt,save,log
from compare22 import historical,header,SET,arr

ISSUE='7b79185e275b8bf503a5a18bd0e91d4f2a3ec109a97f9b614afbb2857a9c7f95'
KNOWN='3c7a7fd0b3e347b5d2e97f5dc0e9379819de05961f13cac4e9278fa6802d8f88'
NAMES=['reported','active','observed_active','relative','preference']

def historic_signs():
    p=ROOT/'historicB/verified.json'
    assert sha(p)==HISTORY
    c=json.loads(p.read_bytes());assert c['later_labels']==False
    v=c['windows']['2020_-1']
    b=read(SCR/'historicB/2020_-1.npz',v['sha'])
    assert (b.year==2020).all()and not (b.active&b.weak).any()
    assert len(np.unique(b.row))==23662
    return b

def fetch(tag,name,y):
    p=ROOT/tag/name
    card=p/'issued.json'
    c=json.loads(card.read_bytes())
    assert c['settings']['mode']==name and c['settings']['labels_through']==2019
    assert c['settings']['program']==ISSUE and c['settings']['scoring']=='all_unfamiliar'
    r=p/f'{y}.json'
    assert sha(r)==c['years'][str(y)]
    stmt=json.loads(r.read_bytes())
    assert stmt['year']==y and stmt['settings']==c['settings']
    assert stmt['run']['max_error']<.0001 and stmt['run']['comparisons']>=3000
    v=read(r.with_suffix('.npz'),stmt['digest'])
    assert v.methods.tolist()==NAMES
    assert v.ids.shape==(len(v.row),5,128)and np.isfinite(v.scores).all()
    assert np.isin(v.ids,v.risks).all() and (np.diff(np.sort(v.ids,axis=2),axis=2)>0).all()
    return v,sha(card)

def price_features(v,k):
    ids=v.ids[:,k,:10];q,r=ids.shape
    log=v.scores[:,k,:,:]
    rr=np.full(20429,-1,'i4');rr[v.risks]=np.arange(len(v.risks))
    ix=rr[ids]
    assert (ix>=0).all()
    static=v.intercept[ix]
    score=[]
    for j in [0,1]:
        # Probability on the full unfamiliar set and a residual over the
        # protein-only starting energy.
        score.extend([log[:,:,j]-v.normalizer[:,j:j+1],log[:,:,j]-static[:,:,j]])
    score.extend([log[:,:,2],np.broadcast_to(np.log1p(np.arange(r)),(q,r))])
    # All top-ten alternatives come from the same ligand.
    for j in [0,1,3,4]:
        score.append((v.ids[:,j,None,:10]==ids[:,:,None]).any(2))
    fields=np.stack(score,2).astype('f')
    assert np.isfinite(fields).all()
    return fields

def fit_price(v,k,labels):
    wanted=v.row[:,None].astype('i8')*20429+v.ids[:,k,:10]
    address=labels.row.astype('i8')*20429+labels.target
    assert np.unique(address).size==len(address)
    ya=np.isin(wanted,address[labels.active.astype(bool)]).ravel()
    yw=np.isin(wanted,address[labels.weak.astype(bool)]).ravel()
    assert not (ya&yw).any()
    x=price_features(v,k).reshape(len(ya),-1)
    mu=x.mean(0,dtype='d');sd=x.std(0,dtype='d').clip(.35)
    x=np.clip((x-mu)/sd,-4,6)
    spec=dict(center=mu.tolist(),scale=sd.tolist(),active=int(ya.sum()),weak=int(yw.sum()),
              forecasts=int(len(ya)),n=len(v.row),year=2020)
    for name,obs in [('hit',ya),('miss',yw)]:
        if obs.sum()>=5:
            # Strong shrinkage is important near the rare-event floor.
            m=LogisticRegression(C=.013,max_iter=220,solver='lbfgs',tol=1.e-9)
            m.fit(x,obs)
            spec[name]=dict(slope=m.coef_[0].tolist(),offset=float(m.intercept_[0]))
        else:
            spec[name]=dict(slope=[0.]*x.shape[1],offset=float(np.log((.5+obs.sum())/(.5+len(x)-obs.sum()))))
    return spec

def charge(v,k,spec):
    x=price_features(v,k)
    std=np.clip((x-spec['center'])/spec['scale'],-4,6)
    f=lambda obj:expit(std@np.asarray(obj['slope'])+obj['offset'])
    return np.stack([f(spec['hit']),f(spec['miss'])],axis=2).astype('f')

def fuse(matrices,weights,temp=4.):
    # Duplicates may occur across the input lists but never in the output.
    # Receptor id determines an exact tie after summing reciprocal ranks.
    q=len(matrices[0]);roster=np.empty((q,32),'i2')
    widths=[m.shape[1]for m in matrices]
    power=np.concatenate([w/(temp+np.arange(n))for w,n in zip(weights,widths)])
    assert len(weights)==len(widths)and all(w>=0 for w in weights)
    for i in range(0,q,1024):
        ids=np.column_stack([a[i:i+1024]for a in matrices])
        n,p=ids.shape
        idx=np.argsort(ids,axis=1,kind='stable')
        axis=np.take_along_axis(ids,idx,axis=1)
        flags=np.ones((n,p),bool)
        flags[:,1:]=axis[:,1:]!=axis[:,:-1]
        values=np.add.reduceat(power[idx].ravel(),np.flatnonzero(flags.ravel()))
        score=np.full((n,p),-1.)
        score[flags]=values
        top=np.argsort(-score,axis=1,kind='stable')[:,:32]
        roster[i:i+n]=np.take_along_axis(axis,top,1)
    assert (np.diff(np.sort(roster,axis=1),axis=1)>0).all()
    return roster

def base_orders(h):
    k={name:np.concatenate([t['ids'][:,j,:32]for t in h.dated])for j,name in enumerate(h.arms)}
    p,c,stamp=header('entryA',False,'aligned')
    assert stamp==KNOWN
    old=[arr(p/f'{y}.npz',c['years'][str(y)]['file'],
       ['row','resident','known_active','known_weak','nominations','report2020'])for y in range(2021,2024)]
    cat=lambda name:np.concatenate([r[name]for r in old])
    np.testing.assert_array_equal(cat('resident'),h.known)
    np.testing.assert_array_equal(cat('row'),h.row)
    full=np.take_along_axis(cat('nominations'),cat('report2020'),axis=1)
    return k,full,np.stack([cat('known_active')[:,9],cat('known_weak')[:,9]],axis=1)

def apply(tag,dest,labels,archive,snapshot,name):
    f=dest/(name+'.npz')
    r=f.with_suffix('.json')
    if r.exists():
        d=json.loads(r.read_bytes())
        assert d['source']==sha(__file__) and d['digest']==sha(f)
        return name,sha(r)
    h,older,near,prior=archive
    c0,sig=fetch(tag,name,2020)
    np.testing.assert_array_equal(np.sort(c0.row),np.unique(labels.row))
    tariffs=[fit_price(c0,j,labels)for j in range(5)]
    del c0
    daily=[];probs=[]
    for y,a in enumerate(h.dated,2021):
        v,i=fetch(tag,name,y)
        assert i==sig
        np.testing.assert_array_equal(a['row'],v.row)
        np.testing.assert_array_equal(a['risk'],np.sort(v.risks))
        daily.append(v.ids)
        probs.append(np.stack([charge(v,j,tariffs[j])for j in range(5)],1))
        del v
    ids=np.concatenate(daily)
    value=np.concatenate(probs)
    assert value.shape==(60751,5,10,2)
    # Keep reported, active and relative as a purely new model.
    front=fuse([ids[:,k,:32]for k in [0,1,3,4]],[.36,.26,.16,.22])
    pseudo=older['pseudo']
    joint={}
    for scheme,k in [('inductive',front),('residual',ids[:,3,:32]),
                     ('active',ids[:,1,:32]),('unconditional',ids[:,0,:32])]:
        for key,mass in [('stable',.7),('equal',.5),('inverted',.3)]:
            joint[scheme+'_'+key]=fuse([pseudo,k],[mass,1.-mass],3.)
    joint['three']=fuse([pseudo,front,near],[.58,.25,.17])
    joint['across']=fuse([pseudo,older['native'],older['annotation'],older['sequence'],front],
                      [.31,.12,.18,.12,.27])
    # An additional nomination may be accepted only if its forecast exceeds
    # the opportunity cost of displacing the tenth supported target.
    best=(value[:,:,:,0]-.35*value[:,:,:,1]).reshape(len(value),-1).argmax(1)
    rows=np.arange(len(best))
    pick=ids[:,:,:10].reshape(len(value),-1)[rows,best]
    estimates=value.reshape(len(value),-1,2)[rows,best]
    assert not (pick[:,None]==h.known).any()
    digest=save(f,True,first=pick,priority=estimates,cut=prior,valid=value[:,:,0,:],
             novel=front,**joint)
    doc=dict(source=sha(__file__),input=sig,masked_history=HISTORY,base=snapshot,known=KNOWN,
           name=name,digest=digest,calibrators=tariffs,fusion=list(joint),used_later_labels=False)
    log('PLACED',name,[(b['active'],b['weak'])for b in tariffs],digest)
    return name,receipt(r,doc)

def run(tag,output,modes):
    started=time.monotonic()
    h=historical()
    data=(h,*base_orders(h))
    labels=historic_signs()
    dest=ROOT/output
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=min(THREADS,4))as pool:
            tickets=list(pool.map(lambda name:apply(tag,dest,labels,data,SET,name),modes.split(',')))
    log('ISSUED',receipt(dest/'manifest.json',dict(program=sha(__file__),modes=dict(tickets),
         calendar=HISTORY,previous=SET,units=modes.split(','),seconds=round(time.monotonic()-started,2))))
if __name__=='__main__':run(*sys.argv[1:])
