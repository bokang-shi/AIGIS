"""Transport within-set evidence onto two new membership policies without moving entrants."""
LATE='d8f3bac0c55289dac573ea23ba24c2a8d6174c02d4c88cc7a7ce5aa1ed77a391'
STAMP='e341c210b8c0382b4d5a76d4f3e052aebf8300041893bc2b86add44b30b989f0'
INPUTS={'ind':'b642ad4429478fe1a93de3197ced3ad0b4daab3e20db053ff9845caeb9df318b',
        'joint':'358245108df6a260000853a275e984bb760dbe8603dc38d23c66afb7321b3ca9'}
import os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import residual_issue22 as s
from io22 import HOME
from residual22 import (BASE,MODELS,THREADS,ORDERS,PLAN,TASK,SEEDS,TAKE,
                        sha,signed,note,log,load,save,seal,roster,LATER)
from assessment22 import observations,write
from signal_read22 import METRICS,ANCHORS


def transport(first,second,votes,mode):
    n=len(first);j=np.arange(10)
    identical=(second==first).all(1)
    shared=second[:,:,None]==first[:,None,:]
    known=shared.any(2)
    oldslot=shared.argmax(2)
    assert (known.sum(1)>0).all()
    assert (shared.sum(1)<=1).all() and (shared.sum(2)<=1).all()
    rank=np.broadcast_to(j,known.shape)
    lookup=np.arange(n)[:,None]
    corrections={}
    def exchange(view,key):
        name=view+'__'+key
        if name not in corrections:
            # Positive values demote a common item. No contribution from new items.
            changed=np.argsort(votes[name],axis=1)[lookup,oldslot]
            corrections[name]=np.where(known,changed-oldslot,0).astype('f')
        return corrections[name]
    def move(delta,keep,weight,guard):
        # Remove fixed addresses, apply displacement in the remaining pool, then reinsert them.
        unlocked=known&(rank>=keep)
        if guard=='same':unlocked &= identical[:,None]
        if guard=='stationary':unlocked &= (rank==oldslot)
        u=np.where(unlocked,rank+weight*delta,100+rank)
        order=np.argsort(u,axis=1,kind='stable')
        idx=np.where(unlocked,order[lookup,np.maximum(0,np.cumsum(unlocked,axis=1)-1)],rank)
        assert (idx[~unlocked]==rank[~unlocked]).all()
        assert (np.sort(idx,axis=1)==rank).all()
        return idx.astype('u1')
    early='sign_0_20' if mode=='ind' else 'sign_1_20'
    head='separate' if mode=='ind' else 'direct'
    tail='activity_3_20' if mode=='ind' else 'order_3_40'
    early_shift=exchange(head,early)
    tail_shift=exchange('aligned' if mode=='ind' else 'mix',tail)
    for v in ('direct','aligned','separate','displaced','mix'):
        for action in [early,tail,'preference_1_20','order_3_20','sign_3_40','preference_3_40','order_1_20','activity_3_20']:
            change=exchange(v,action)
            for guard in ['all','stationary']:
                yield v+'__'+action+'_'+guard,move(change,int(action.split('_')[1]),1.,guard)
    for guard in ('all','stationary','same'):
        for keep in ((0,1,3)if mode=='ind'else(1,3)):
            # Combining a prefix expert and a tail expert never compares raw neural logit scales.
            piece=np.where(oldslot<3,early_shift,tail_shift)
            consensus=np.stack([exchange(key,'sign_1_20')for key in ('aligned','separate','direct')])
            for name,delta in [('prefix',piece),('average',.5*(early_shift+tail_shift)),
                  ('agree',np.median(consensus,axis=0)),('signed',consensus.mean(0)),
                  ('joint_tail',np.where(oldslot<3,early_shift,.5*(early_shift+tail_shift))),
                  ('weak',.5*(exchange('mix','preference_1_20')+early_shift)),
                  ('quiet',np.where(oldslot<3,early_shift,exchange('aligned','preference_3_20')))]:
                yield f'fused__{name}_{keep}_{guard}',move(delta,keep,1.,guard)

def run(unit,source):
    proof=HOME/'inputs/ranking/orders_v15.json'
    meta=signed(proof,STAMP)
    assert not meta['labels'] and meta['reference']=='142cbd0667063f3e6e0846d6f4e3d62b15a8805cfd478a29db7cfd0af9d75641' and meta['packet']==LATE
    nxt=load(proof.with_suffix('.npz'),LATE,['q','axis','fold','target','balanced'])
    dest=BASE/unit;dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'verified.json').exists()
    z,old=roster()
    q=z['q'];axis=z['axis'];fold=z['fold'];n=len(q)
    for field in ('q','axis','fold'):np.testing.assert_array_equal(z[field],nxt[field])
    cards={};sets={};archives={}
    for mode in ['ind','joint']:
        path=BASE/source/(mode+'.json')
        rec=signed(path,INPUTS[mode]);cards[mode]=sha(path)
        assert rec['positions']==ORDERS and rec['code']==sha(s.__file__)and rec['mode']==mode
        assert rec['plan']==sha(PLAN) and not rec['labels']
        deck=load(path.with_suffix('.npz'),rec['issued'])
        np.testing.assert_array_equal(deck.pop('q'),q)
        assert len(deck)==rec['proposals']==485
        for name,v in deck.items():
            assert np.array_equal(np.sort(v,axis=1),np.broadcast_to(np.arange(10),(n,10)))
        for field in ['target','balanced']:
            i=int(mode=='joint');base=nxt[field][:,i]
            assert (np.diff(np.sort(base,axis=1),axis=1)>0).all() and np.isin(base,axis).all()
            estimates=dict(transport(z['target'][:,i],base,deck,mode))
            sets[(mode,field)]=estimates
            archives[mode+'_'+field]=save(dest/(mode+'_'+field+'.npz'),q=q,**estimates)
    seal0=note(dest/'issued.json',dict(plan=sha(PLAN),inputs=cards,labels=False,v12=ORDERS,v15=STAMP,predictions=archives,script=sha(__file__)))
    obs,v,_,_=observations(q,axis)
    from carrier_eval20 import interval
    p=v.population(obs,np.arange(n),axis)
    np.testing.assert_array_equal(p.fold,fold)
    more=load(Path(os.environ['BEN'])/'inputs/bank_later.npz',LATER,['groups','distant'])
    np.testing.assert_array_equal(p.g,more['groups'][q])
    distant=more['distant'][q].astype(bool)
    good=p.n>0;both=good&(p.w>0);every=np.ones(n,bool)
    assert (int(good.sum()),int(both.sum()))==(14631,6119)
    masks=dict(ap=good,pref=both,recall=good)
    denom=dict(ap=18164,recall=18164,pref=6481)
    tables={k:[]for k in ['scores','effects','roles','subsets','controls']}
    subsets={'multiple':p.n>1,'single':p.n==1,'mixed':both,'distant':distant,'weak_only':~good&(p.w>0)}
    for field in ['target','balanced']:
      for i,mode in enumerate(['ind','joint']):
        base=nxt[field][:,i]
        def evaluate(order):
            meas=v.measures(p,order)
            y=p.y[np.arange(n)[:,None],order[:,:3]]
            meas['a3']=(y>0).sum(1)
            meas['w3']=(y<0).sum(1)
            return meas
        initial=evaluate(old[mode+'__original'])
        before=evaluate(base)
        def full(key,values):
            mask=masks.get(key,every)
            if key not in METRICS:return int(values[key].sum())
            delta=(values[key][mask].astype('d')-initial[key][mask]).sum()
            return float(ANCHORS[mode][METRICS.index(key)]+delta/denom.get(key,1.))
        assert abs(full('ap',before)-dict(target=[.7799124933,.8249894067],balanced=[.7796785388,.8246470144])[field][i])<1.e-7
        def grade(item):
            name,idx=item
            view,policy=name.split('__')
            actual=np.take_along_axis(base,idx,1)
            z1=evaluate(actual)
            for key in ['a10','w10','recall']:np.testing.assert_array_equal(z1[key],before[key])
            tags=dict(slate=field,mode=mode,view=view,policy=policy)
            row=dict(**tags,changed=int((actual!=base).any(1).sum()),leaders=int((actual[:,0]!=base[:,0]).sum()))
            effect=[];roles=[];strata=[]
            for key in (*METRICS,'a3','w3'):
                mask=masks.get(key,every)
                delta=z1[key].astype('d')-before[key]
                amount=delta[mask];adj=len(amount)/denom.get(key,1)
                row[key]=full(key,z1)
                if key in ['a10','w10','recall']:continue
                d=interval(amount,p.g[mask])
                effect.append(dict(**tags,metric=key,n=len(amount),change=amount.sum()/denom.get(key,1),
                       low=d['low']*adj,high=d['high']*adj,groups=d['groups'],up=int((amount>1.e-8).sum()),
                       down=int((amount< -1.e-8).sum()),unscaled_min=d['minimum_omission'],unscaled_max=d['maximum_omission']))
                if key in ('ap','pref','a3','w3'):
                    for k in range(4):
                        m=mask&(fold==k)
                        roles.append(dict(**tags,role=k,metric=key,n=m.sum(),net=delta[m].sum(),mean=delta[m].mean()))
                if policy in ('prefix_1_all','preference_1_20_all','order_3_40_all','sign_1_20_all','sign_0_20_all'):
                    for tag,t in subsets.items():
                        m=mask&t
                        if m.any():strata.append(dict(**tags,subset=tag,metric=key,n=m.sum(),net=delta[m].sum(),
                                                      **interval(delta[m],p.g[m])))
            return [row],effect,roles,strata
        data={'reference__v15':np.broadcast_to(np.arange(10),(n,10)),**sets[mode,field]}
        with ThreadPoolExecutor(max_workers=min(THREADS,9))as pool:
            for result in pool.map(grade,data.items()):
                for key,rows in zip(tables,result):tables[key].extend(rows)
        for name,idx in data.items():
            if not name.startswith('aligned__'):continue
            tag=name.split('__')[1]
            a=evaluate(np.take_along_axis(base,idx,1))
            for ref in ['direct','separate','displaced']:
                b=evaluate(np.take_along_axis(base,data[ref+'__'+tag],1))
                for k in ('ap','pref','a3','w3','a1','w1'):
                    mask=masks.get(k,every)
                    t=a[k][mask].astype('d')-b[k][mask]
                    tables['controls'].append(dict(slate=field,mode=mode,policy=tag,reference=ref,metric=k,n=len(t),
                            change=t.sum()/denom.get(k,1),**interval(t,p.g[mask])))
        log('TOP',mode,max((x for x in tables['scores']if x['slate']==field and x['mode']==mode and x['view']!='displaced'),key=lambda a:a['ap']))
    hashes={k:write(dest,k,vals)for k,vals in tables.items()}
    marker=note(dest/'verified.json',dict(tables=hashes,code=sha(__file__),issued=seal0,plan=sha(PLAN),selection='development',
                 membership='fixed',earlier_unchanged=3533,a3_w3='eligible later counts only',uses_independent_holdouts=False))
    log('DONE',marker)
if __name__=='__main__':run(*sys.argv[1:])
