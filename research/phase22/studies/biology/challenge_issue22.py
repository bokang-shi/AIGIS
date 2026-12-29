"""Seal action choices using only receiving predictions and pinned addresses."""
import os,sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
import challenge22 as learn
from challenge22 import (BASE,MODELS,FAST,THREADS,PLAN,ACTIONS,ORDERS,SETS,A,B,WIDTH,sha,save,load,
                        note,signed,log,roster,STITCH,seal)
SOURCE='54996a536dbf89699aedc35cb2bcb07178ec02c36c2b487521ccf4f10ed60f93'
def packet(role,mode,series,j):
    root=BASE/series/mode/f'role{role}'
    parent=root/'verified.json';fitpin=sha(parent);d=signed(parent,fitpin)
    assert d['inputs']==ORDERS and d['plan']==sha(PLAN) and d['context']['run']==STITCH[mode][1]
    assert d['group_disjoint'] and not d['held_labels'] and d['code']==sha(learn.__file__)==SOURCE
    f=root/f'part{j}';proof=d['parts'][str(j)]
    rec=signed(f/'verified.json',proof);cfg=rec['setup']
    assert not cfg['group_overlap'] and not cfg['receiving_labels']
    assert cfg['role']==role and cfg['mode']==mode and cfg['source']==SOURCE
    assert cfg['comparison']==d['context'] and cfg['plan']==sha(PLAN)
    for view in SETS:
        for head in ACTIONS:
            key=view+'__'+head
            c=rec['models'][key]
            r=signed(f/(key+'.json'),c['receipt'])
            model=MODELS/series/mode/f'role{role}'/f'part{j}'/(key+'.txt')
            assert c['rounds']>=1 and r['setup']==cfg and r['weight']==c['weights']==sha(model)
    fast=FAST/series/mode/f'role{role}'/f'part{j}.npz'
    x=load(fast,rec['forecast'])
    q=x.pop('q');ids=x.pop('ids')
    assert seal(q)==cfg['hold'] and len(q)==cfg['receiving']
    assert all(z.shape==(len(q),len(A)) and np.isfinite(z).all()for z in x.values())
    assert set(x)=={view+'__'+task for view in SETS for task in ACTIONS}
    return role,j,q,ids,x,dict(fit=fitpin,receipt=proof)
def policies(x):
    n=len(x);raw,util,weak,change,price,select=expit(x).transpose(2,0,1)
    rows=np.arange(n)
    original=np.broadcast_to(np.arange(10),(n,10))
    rate=.50*raw+.50*util
    benefit=change*(2.*rate-1.)
    harm=price*(2.*weak-1.)
    select_bonus=np.sqrt(change*price)*(2.*select-1.)
    def single(margin,start,scope,level):
        agree=A>=start
        if scope=='order':agree&=B<10
        if scope=='admit':agree&=B>=10
        # The first feasible action wins only if it exceeds the threshold.
        candidate=margin/(A+1.)**.52
        p=np.where(agree[None,:],candidate,-np.inf).argmax(1)
        use=margin[rows,p]>level
        r=rows[use];a=A[p[use]];b=B[p[use]]
        v=original.copy();v[r,a]=b
        same=b<10;v[r[same],b[same]]=a[same]
        return v
    def potential(m):
        # Each candidate has a comparison against all ten original seats.
        # Its mean signed difference estimates its score relative to that centre.
        z=np.zeros((n,WIDTH),'f')
        for j in range(WIDTH):
            if j<10:z[:,j]-=m[:,A==j].sum(1)
            z[:,j]+=m[:,B==j].sum(1)
        return z*.1
    def arrange(values,start,end):
        out=original.copy()
        out[:,start:]=np.argsort(-values[:,start:end],axis=1,kind='stable')[:,:10-start]+start
        return out
    yield 'primary',single(benefit,1,'both',0.)
    yield 'lead',single(benefit,0,'both',0.)
    yield 'keep',single(benefit,1,'order',0.)
    yield 'admit',single(benefit,1,'admit',0.)
    robust=change*(2*np.minimum(raw,util)-1.)
    weak_filter=np.where(raw>=.45,-harm+benefit,-np.inf)
    yield 'veto',single(weak_filter,2,'admit',.04)
    yield 'rescue',single(robust,0,'admit',.016)
    scorecards={'active':benefit,'wins':rate-.5,'surplus':robust,
                'safe':benefit-.10*harm,'priced':benefit-.40*harm,'preference':benefit+.33*select_bonus-.07*harm}
    for tag,m in scorecards.items():
        yield tag+'_strict',single(m,0,'both',.018)
        yield tag+'_position',single(m,0,'order',.006)
        yield tag+'_slot',single(m,3,'admit',.004)
        u=potential(m)
        prior=np.log(11./np.minimum(11,np.arange(1,WIDTH+1)))[None,:]
        yield tag+'_open',arrange(u,0,WIDTH)
        yield tag+'_inside',arrange(u,1,10)
        yield tag+'_stable',arrange(u+.042*prior,0,WIDTH)
        yield tag+'_protect',arrange(u+.027*prior,1,WIDTH)
        yield tag+'_priority',arrange(u+.075*prior,3,WIDTH)
def run(unit,series,mode):
    z,_=roster();n=len(z['q'])
    target=BASE/unit;target.mkdir(exist_ok=True,parents=True)
    p=target/(mode+'.json')
    if p.exists():
        r=signed(p,sha(p));assert r['code']==sha(__file__)and sha(p.with_suffix('.npz'))==r['issued'];return
    deck=np.zeros((n,WIDTH),'i2')
    unfilled=np.ones(n,bool);pins={};raw={k:np.empty((n,len(A),len(ACTIONS)),'f')for k in SETS}
    def pick(j):return packet(j//4,mode,series,j%4)
    with ThreadPoolExecutor(max_workers=min(THREADS,12))as pool:
        for k,j,q,ids,values,proof in pool.map(pick,range(16)):
            rid=np.searchsorted(z['q'],q)
            np.testing.assert_array_equal(z['q'][rid],q)
            assert np.all(z['fold'][rid]==k) and np.all(unfilled[rid])
            deck[rid]=ids;unfilled[rid]=False;pins[f'{k}_{j}']=proof
            for name in SETS:
                for l,key in enumerate(ACTIONS):raw[name][rid,:,l]=values[name+'__'+key]
    np.testing.assert_array_equal(deck[:,:10],z['target'][:,int(mode=='joint')])
    assert not np.any(unfilled) and np.isin(deck,z['axis']).all()and(np.diff(np.sort(deck,1),axis=1)>0).all()
    def issue(name):
        result={}
        for tag,data in policies(raw[name]):
            assert data.shape==(len(deck),10)and data.min()>=0 and data.max()<WIDTH
            assert np.all(np.diff(np.sort(data,1),axis=1)>0)
            if tag=='primary':assert (data[:,0]==0).all()
            result[name+'__'+tag]=data.astype('u1')
        return result
    result={}
    with ThreadPoolExecutor(max_workers=min(4,THREADS))as pool:
        for r in pool.map(issue,raw):result.update(r)
    pin=save(p.with_suffix('.npz'),deck=deck,q=z['q'],fold=z['fold'],axis=z['axis'],**result)
    receipt=note(p,dict(issued=pin,policies=list(result),model=series,plan=sha(PLAN),jobs=pins,
      code=sha(__file__),version=ORDERS,mode=mode,labels=False,job=os.environ['PBS_JOBID']))
    log('ISSUED',mode,len(result),receipt)
if __name__=='__main__':run(*sys.argv[1:3],['ind','joint'][int(sys.argv[3])-1])
