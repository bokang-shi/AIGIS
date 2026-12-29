"""Recover signed biological supporters and test placement under a fixed budget.

All choices and prices are frozen before scoring. A policy either keeps the
established ten or replaces one explicitly identified position. No reranking
or label-defined eligibility is allowed. Query groups are for inference of
sampling uncertainty after the lists have been sealed.
"""
from pathlib import Path
import numpy as np
import os,sys,time,hashlib
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from support22 import ROOT,KNOWN,INVENTORY,SET,stamp,header,pin,arr,receipt,read,save,sha,log,historical,THREADS
from compare22 import outcomes,EVENT,counts,diff,details,write
CODE='e0a60a78389b603250c9264284b6f1ac9d83b7e55d67d9a7a8a8d5af167f5173'

def prices(h):
    path,rec,c=header('entryA',False,'aligned')
    assert c==KNOWN
    keys=['row','resident','known_active','known_weak','known_report']
    records=[arr(path/(str(y)+'.npz'),rec['years'][str(y)]['file'],keys)for y in (2021,2022,2023)]
    def full(k):return np.concatenate([v[k]for v in records])
    np.testing.assert_array_equal(h.row,full('row'))
    np.testing.assert_array_equal(h.known,full('resident'))
    a,w=full('known_active'),full('known_weak')
    assert a.shape==w.shape==h.known.shape and np.min(a)>=0. and np.min(w)>=0.
    np.testing.assert_allclose(a+w,full('known_report'),rtol=.00001)
    return a,w
def nominations(source,h):
    p=ROOT/source
    f=p/'issued.json'
    meta=pin(f,sha(f));cfg=meta['cfg']
    assert not meta['held_outcomes']and cfg['source']==CODE and cfg['annual']==SET and not cfg['masks']
    assert cfg['identity']==stamp(h.row)and cfg['inputs']==INVENTORY
    records=[]
    for y in [2021,2022,2023]:
        rec=pin(p/f'{y}.json',meta['years'][str(y)])
        assert rec['cfg']==cfg
        v=read(p/f'{y}.npz',rec['digest'])
        match=np.flatnonzero(h.year==y)
        np.testing.assert_array_equal(v.row,h.row[match])
        assert np.isin(v.orders,h.dated[y-2021]['risk']).all()
        assert v.names.tolist()==rec['policies']and len(v.names)==33
        if records:np.testing.assert_array_equal(records[0].names,v.names)
        records.append(v)
    orders=np.concatenate([r.orders for r in records],axis=0)
    signals=np.concatenate([r.signals for r in records],axis=0)
    assert orders.shape==(len(h.row),33,32) and signals.shape==(len(h.row),33,10)
    assert np.isfinite(signals).all()
    assert not np.any((orders[:,:,0,None]==h.known[:,None,:]))
    assert np.array_equal(orders[:,v.names.tolist().index('prior')],np.concatenate(
        [t['ids'][:,h.arms.index('pseudo'),:32]for t in h.dated]))
    return v.names.tolist(),orders,signals,sha(f)
def policy(a,w,hits):
    ii=np.arange(len(a))
    base,penalty,high,regional,place,confirm,attention,previous,rarity,biology=hits.T
    consensus=(base>=.28)&(base>=penalty)&(confirm>.28)
    strong=(attention>.72)&(base>.13)&(high>.4)
    aligned=(regional>place+.08)&(confirm>.34)
    ready=(consensus|strong|aligned)
    for selection in ('last','active','compete','selective'):
        if selection=='last':pos=np.full(len(a),9,'i1')
        else:
            weight={'active':0.,'compete':.20,'selective':.6}[selection]
            # Penalise removal from earlier ranks. Ties retain the earlier position.
            margin=(a[:,5:]-weight*w[:,5:])*np.sqrt(10./np.arange(6.,11.))
            pos=(9-np.argmin(margin[:,::-1],axis=1)).astype('i1')
        cost=a[ii,pos];risk=w[ii,pos]
        options={'always':np.ones(len(a),bool),'floor':cost<=.001,
                 'two':cost<=.002,'low':cost<=.004,'weak':cost<.20*risk,'avoid':cost<.50*risk,
                 'highrisk':(risk>cost)&(cost<.004),'consensus':consensus&(cost<.004),
                 'strong':strong&(cost<.004),'aligned':aligned&(cost<.004),
                 'verified':ready&(cost<.002),'relaxed':ready&(cost<.008),
                 'likely':(cost<=.002)&(base>penalty)&(attention>.45)}
        for rule,take in options.items():
            yield selection,rule,pos,take
def score(h,b,name,ids,decisions):
    ranks,_,_,_=details(h,b,'panel',name,ids,'profile',None)
    i=np.arange(len(h.row));use=b.count>0
    changes=[]
    exposed=ids[b.q,0]==b.t
    assert not np.any(exposed&b.role)
    prior=None;indices=np.arange(1,11)
    for choice,rule,position,take in decisions:
        if choice!=prior:
            before=b.base.a[i,position]
            before_w=b.base.w[i,position]
            active=np.zeros(len(h.row),'i1');weak=active.copy()
            active[b.q[exposed]]=b.active[exposed]
            weak[b.q[exposed]]=b.weak[exposed]
            assert active.sum()==np.sum(exposed&b.active)
            assert weak.sum()==np.sum(exposed&b.weak)
            x=b.base.a.copy()
            x[i,position]=active
            changed=(x*np.cumsum(x,1)/indices).sum(1)/np.maximum(1,b.count)-b.base.ap
            prior=choice
        d,lo,hi,groups,leave,up,down=diff((changed*take)[use],b.group[use])
        addition=int(active[take].sum());displaced=int(before[take].sum())
        extra=int(weak[take].sum());removed=int(before_w[take].sum())
        activated=exposed&b.active&take[b.q]
        assert int(activated.sum())==addition
        changes.append(dict(method=name,slot=choice,gate=rule,admitted=int(take.sum()),
            mean_slot=float((position[take]+1).mean())if take.any()else 0.,
            active=addition,lost=displaced,net=addition-displaced,weak=extra,removed=removed,net_weak=extra-removed,
            active10=int(b.base.a.sum())+addition-displaced,weak10=int(b.base.w.sum())+extra-removed,
            map10=b.base.map10+d,delta=d,lo=lo,hi=hi,groups=groups,worst_omission=leave,up=up,down=down,
            targets=len(np.unique(b.t[activated])),families=len(np.unique(b.family[activated])),
            by_year='|'.join(str(int(activated[b.end==y].sum()))for y in [2021,2022,2023])))
    return ranks,changes

def run(source,output):
    started=time.monotonic()
    dest=ROOT/output
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'verified.json').exists()
    h=historical()
    names,orders,signals,seal=nominations(source,h)
    a,w=prices(h)
    lists={};policy_digest={}
    for j,k in enumerate(names):
        decisions=list(policy(a,w,signals[:,j,:]))
        policy_digest[k]={u+'_'+v:stamp(np.where(y,x,-1).astype('i1'))for u,v,x,y in decisions}
        lists[k]=decisions
    signed=receipt(dest/'choices.json',dict(algorithm=sha(__file__),proposal=seal,price=KNOWN,choices=policy_digest,
         protected=5,signs=False))
    log('SIGNED',signed)
    b=outcomes(h)
    tables={'ranks':[],'exchange':[],'effects':[]}
    def job(pair):
        j,k=pair
        r,comp=score(h,b,k,orders[:,j,:],lists[k])
        return r,comp
    with ThreadPoolExecutor(max_workers=min(THREADS,12))as pool:
        for r,comp in pool.map(job,enumerate(names)):
            tables['ranks'].extend(r);tables['exchange'].extend(comp)
    x=orders[b.i]
    hit=np.maximum.accumulate(x==b.tn[:,None,None],axis=2)
    for n,k in enumerate(names):
        for ref in ['prior','duet','mixture','uniform_lift','control']:
            if k==ref:continue
            for depth in [1,3,10,32]:
                for field,flag in [('active',b.active),('weak',b.weak)]:
                    use=flag[b.new].astype(bool)
                    u=hit[use,n,depth-1];v=hit[use,names.index(ref),depth-1]
                    for axis,cluster in [('family',b.family),('group',b.h)]:
                        d,lo,hi,g,omit,a1,a2=diff(u.astype('d')-v,cluster[b.new][use])
                        tables['effects'].append(dict(method=k,reference=ref,depth=depth,metric=field,axis=axis,
                           n=len(u),hits=int(u.sum()),base=int(v.sum()),additional=int((u&~v).sum()),lost=int((v&~u).sum()),
                           delta=d,lo=lo,hi=hi,groups=g,omit=omit,up=a1,down=a2))
    for name,n in [('prior',82),('duet',109)]:
        assert next(z for z in tables['ranks']if z['method']==name and z['depth']==10)['active']==n
    files={k:write(dest/(k+'.tsv'),v)for k,v in tables.items()}
    digest=receipt(dest/'verified.json',dict(source=sha(__file__),submission=signed,issued=seal,
           prices=KNOWN,observations=EVENT,tables=files,original=dict(map10=b.base.map10,active=int(b.base.a.sum()),
           weak=int(b.base.w.sum())),seconds=time.monotonic()-started))
    log('ENDPOINTS',digest)
    for k in (1,3,10,32):
        print('TOP',k,max([r for r in tables['ranks']if r['depth']==k],key=lambda v:v['active']))
    print('MIXED',max(tables['exchange'],key=lambda v:v['net']))
if __name__=='__main__':
    with threadpool_limits(limits=1):run(*sys.argv[1:])
