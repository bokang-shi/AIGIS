"""Rerank nominated unfamiliar proteins using calibrated donor support.

Test competing choices for the one unfamiliar position. Distinguish agreement
of multiple nomination rules from agreement of biological routes, repeated
use of a single donor and within-target correction for baseline selectivity.
Everything used in a forecast is available from historical inputs and the
other unlabelled molecules of the same year. The controls independently
reassign donor identities and the receiving molecules' biological evidence.
"""
import sys,time,os
from pathlib import Path
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from risk22 import MODS,edges
from support22 import ROOT,SCR,original,molecule,sha,receipt,read,save,THREADS,log,stamp,historical,reduce,standard
from support_read22 import nominations
from compare22 import SET

OLD='0985584d6a67a8393c5a26a53def94077727b5c7e746ca27d46482b1c24e399d'
SEED=291229
WIDTH=20429
BASES=['consensus','registration','year_lift','prior','duet','concentrated','positive','local',
       'profile','uniform_lift','control','sparse','year_guard','signed']
def prepare(orders,names,h,y,shuffle):
    index=np.flatnonzero(h.year==y)
    z=original(y,-1)
    np.testing.assert_array_equal(h.row[index],z.row)
    inv=np.full(WIDTH,-1,'i4')
    inv[z.risk]=np.arange(len(z.risk))
    tables=orders[index][:,[names.index(k)for k in BASES]]
    assert (inv[tables]>=0).all()
    scaled=edges(z)
    # Put corrections in units of the natural variation seen by each donor.
    x=molecule(z,False)
    donor=(.55*x[:,:,2]+.30*x[:,:,1]+.15*x[:,:,3])
    del x
    upper=np.quantile(donor,.95,axis=0)
    high=(donor-upper[None,:]).clip(0.,8.)
    ranked=np.argsort(np.argsort(-donor,axis=1,kind='stable'),axis=1,kind='stable')
    rarity=1./(1.+ranked.astype('f')/12.)
    x0=donor.mean(0)
    diff=(donor-x0[None,:])/np.maximum(.55,donor.std(0)[None,:])
    views=np.stack([donor,diff,high,rarity],axis=-1).astype('f')
    rng=np.random.default_rng(SEED+y)
    if shuffle=='donor':
        views=views[:,z.exchange]
    elif shuffle=='query':
        views=views[rng.permutation(len(views))]
    else:
        assert shuffle=='actual'
    hist=np.log1p(z.hist)
    hot=hist.mean()
    penalty=np.clip(np.sqrt((hot+.45)/(hist+.45)),.5,2.).astype('f')
    prior=np.zeros(WIDTH,'f')
    ids=tables[:,:7,:12].reshape(-1)
    np.add.at(prior,ids,1.)
    prior/=len(index)*7.
    return z,inv,tables,views,scaled,penalty,prior

def chunk(offset,tables,z,inv,views,scaled,penalty,prior):
    sl=slice(offset,min(len(tables),offset+64))
    names=tables[sl]
    # All nominations are in the union. The biological reranker supplies
    # no identity outside it. Support and controls use the identical set.
    pool,q,r,t=reduce(names.reshape(len(names),-1))
    k=inv[t]
    valid=np.zeros_like(pool,dtype=bool);valid[q,r]=True
    address=np.arange(len(pool))
    def spread(vals):
        out=np.zeros_like(pool,dtype='f')
        out[q,r]=vals
        return out
    def norm(vals):
        return standard(np.where(valid,vals,0.))
    # Map each ranked list back to the left-justified union. Set the
    # padded cells to sentinel addresses only in the search table.
    width=pool.shape[1]
    key=np.where(valid,pool,WIDTH).astype('i8')+address[:,None]*(WIDTH+1)
    search=np.searchsorted(key.ravel(),names+address[:,None,None]*(WIDTH+1))
    assert np.all(key.ravel()[search]==names+address[:,None,None]*(WIDTH+1))
    e=z.index[k]
    strength=views[q[:,None,None]+offset,e]
    mass=z.mass[k]
    # Reconstruct the matched historical gate on each nominated target.
    block=(strength[:,:,:,0]*mass).sum(2)/(mass.sum(2)+.06)
    direct=.74*block+.26*(np.maximum(strength[:,:,:,0],0.)*mass).max(2)
    high=spread(expit(.70*(direct[:,:3].max(1)-1.8)))
    regional=spread(expit(.65*(direct[:,4:7].max(1)-1.7)))
    placebo=spread(expit(.65*(direct[:,7]-1.7)))
    confirm=spread(expit(.72*(np.sort(direct[:,:7],axis=1)[:,-3:].mean(1)-1.1)))
    signed=regional-placebo
    gate=valid&(signed>.08)&(confirm>.34)
    w=scaled[k]
    # Each of eight channels has ten donor positions. In the agreement
    # statistic equal leading donor addresses count as a shared source.
    centered=(w*strength[:,:,:,1]).sum(2)
    rare=(w*strength[:,:,:,3]).sum(2)
    uncommon=(w*strength[:,:,:,2]*penalty[e]).sum(2)
    positive=np.maximum(0.,strength[:,:,:,1])*w
    leader=np.take_along_axis(e,np.argmax(positive,axis=2)[:,:,None],axis=2)[:,:,0]
    support=positive.max(2)
    main=np.argmax(support[:,:7],axis=1)
    source=leader[np.arange(len(main)),main]
    additional=np.where(leader[:,:7]!=source[:,None],support[:,:7],0.).max(1)
    agreement=spread(np.tanh(.75*additional))
    repeat=spread(((leader[:,:7]==source[:,None])&(support[:,:7]>.16)).sum(1)/7.)
    regional_only=spread(expit(np.max(centered[:,4:7],axis=1)-.5))
    language=spread(expit(np.max(centered[:,3:5],axis=1)-.5))
    broad=spread(expit(np.sort(centered[:,:7],axis=1)[:,-3:].mean(1)-.5))
    above=spread(np.tanh(.85*np.max(uncommon[:,:7],axis=1)))
    top=spread(np.max(rare[:,:7],axis=1))
    random=spread(expit(centered[:,7]-.5))
    relative=.30*regional_only+.20*language+.30*broad+.20*top
    independent=.6*agreement+.4*repeat
    def vote(k):
        score=np.zeros(pool.size,dtype='f')
        score[search[:,BASES.index(k),:]]=3./(3.+np.arange(32))
        return score.reshape(pool.shape)
    prior0,consensus,registration,duet,lift,local,control=(
        vote(a)for a in ['prior','consensus','registration','duet','year_lift','local','control'])
    evidence=.45*lift+.30*duet+.25*prior0
    primary=.65*registration+.35*consensus
    pair=.50*consensus+.50*evidence
    corroboration=.26*broad+.2*regional_only+.14*top+.1*agreement+.18*repeat+.12*above
    rarity=norm((.02+evidence)/(.008+prior[pool])**.32)
    affinity=expit(5.*(signed-.08))
    approved=affinity*(.15+.85*confirm)
    rank={
        'joint':lift,
        'cluster':consensus,
        'overlap':.5*prior0+.5*consensus,
        'vote':.5*evidence+.5*primary,
        'rare':.5*rarity+.5*lift,
        'corroboration':.35*pair+.65*corroboration,
        'monopoly':.54*pair+.36*repeat+.1*regional_only,
        'diversity':.54*pair+.36*agreement+.1*regional_only,
        'assay':.52*primary+.28*relative+.20*independent,
        'residual':.46*evidence+.25*relative+.29*above,
        'contrast':.45*evidence+.4*regional_only+.15*top-.24*random,
        'contrast_control':.45*evidence+.4*random+.15*top-.24*regional_only,
        'shift':.54*rarity+.28*lift+.12*relative+.06*above,
        'peers':.20*duet+.45*lift+.15*corroboration+.20*relative,
        'local':.46*local+.22*language+.16*top+.16*above,
        'static':.7*prior0+.3*control,
    }
    for key,score in [('register',primary),('atlas',evidence),('vote',pair),('consensus',consensus),
                      ('single',prior0),('popularity',rarity),('full',lift)]:
        rank[key+'_boost']=.6*score+.32*approved+.08*above
        rank[key+'_admit']=score+.34*gate+.11*signed
        rank[key+'_verified']=score+.56*gate+.10*corroboration
        rank[key+'_select']=score+.62*gate*score+.18*signed+.20*repeat
    signals=np.stack([high,regional,placebo,confirm,agreement,repeat,above,consensus,prior0,lift,top,broad],2)
    assert np.isfinite(signals).all()
    out={};stat={}
    for name,v in rank.items():
        score=np.where(valid,v,-np.inf)
        top=np.argpartition(-score,31,axis=1)[:,:32]
        # Stabilise the boundary and order, including exact equal scores.
        boundary=np.take_along_axis(score,top,axis=1).min(1)
        keep=score>=boundary[:,None]
        sort=np.argsort(-np.where(keep,score,-np.inf),axis=1,kind='stable')[:,:32]
        assert np.isfinite(np.take_along_axis(score,sort,axis=1)).all()
        out[name]=np.take_along_axis(pool,sort,axis=1)
        stat[name]=signals[address,sort[:,0]]
    np.testing.assert_array_equal(out['cluster'],names[:,BASES.index('consensus')])
    np.testing.assert_array_equal(out['joint'],names[:,BASES.index('year_lift')])
    return sl,np.stack(list(out.values()),axis=1),np.stack(list(stat.values()),axis=1),list(rank)

def run(label,action):
    dest=ROOT/label
    dest.mkdir(exist_ok=True,parents=True)
    h=historical()
    names,orders,_,seal=nominations('mediatedA',h)
    assert seal==OLD
    cfg=dict(source=sha(Path(__file__)),parent=seal,annual=SET,identity=stamp(h.row),action=action,
             arms=BASES,seed=SEED,labels=False)
    cards={}
    for y in (2021,2022,2023):
        path=dest/(str(y)+'.npz')
        disk=path.with_suffix('.json')
        if disk.exists():
            card=read_card(disk)
            assert card['cfg']==cfg and sha(path)==card['digest']
            cards[str(y)]=sha(disk)
            continue
        with threadpool_limits(limits=6,user_api='blas'):
            z,inv,tables,views,scaled,penalty,prior=prepare(orders,names,h,y,action)
        n=len(tables)
        ledger={}
        def work(i):return chunk(i,tables,z,inv,views,scaled,penalty,prior)
        with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=min(12,THREADS))as pool:
            for sl,out,stats,keys in pool.map(work,range(0,n,64)):
                if not ledger:
                    ledger=dict(names=np.asarray(keys),orders=np.empty((n,len(keys),32),'i2'),
                                signals=np.empty((n,len(keys),12),'f'))
                ledger['orders'][sl]=out
                ledger['signals'][sl]=stats
                if not sl.start%4096:log('SCORED',y,sl.start,n)
        a=ledger['orders']
        assert np.isin(a,z.risk).all() and (np.diff(np.sort(a,axis=2),axis=2)>0).all()
        raw=save(path,True,row=z.row,**ledger)
        cards[str(y)]=receipt(disk,dict(cfg=cfg,digest=raw,clock=z.stamp,count=n,policies=keys))
        log('ISSUED',y,cards[str(y)])
    log('SEALED',receipt(dest/'issued.json',dict(cfg=cfg,years=cards)))
def read_card(path):
    import json
    return json.loads(path.read_bytes())
if __name__=='__main__':run(*sys.argv[1:])
