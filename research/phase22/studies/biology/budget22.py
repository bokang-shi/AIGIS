"""Select independent, nonconflicting improvements to the original list."""
import os,sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
import challenge22 as learn
from challenge22 import (BASE,MODELS,FAST,THREADS,PLAN,ACTIONS,ORDERS,SETS,A,B,WIDTH,sha,save,load,
                        note,signed,log,roster,STITCH,seal)
# Distinct challengers compete for fixed positions.
from scipy.optimize import linear_sum_assignment
from pathlib import Path
from challenge_issue22 import packet
SAFE=Path(__file__).with_name('BUDGET.md')
OLD={'ind':'1a0b3a527946044179b2bbcb41eab9bf7b97aa0ac70dbed43288e74bdcc505f7',
     'joint':'cda5c977ca64237c95e4adec0355317d2decb0443ee2a03fd06af96725b1d1b3'}
EXTERNAL=B>=10
assert np.array_equal(A[EXTERNAL],np.repeat(np.arange(10),WIDTH-10))
assert np.array_equal(B[EXTERNAL],np.tile(np.arange(10,WIDTH),10))

def assign(w,start):
    n=len(w);m=10-start
    kept=np.tile(np.arange(10,dtype='u1'),(n,1))
    scores=w.reshape(n,10,WIDTH-10)[:,start:]
    if m==1:
        c=scores[:,0].argmax(1);r=np.arange(n)
        kept[:,start]=np.where(scores[r,0,c]>0,c+10,start)
        return kept
    # Columns at the right stand for no action. Only strictly positive
    # real columns can be used. Ties at zero must always retain the target.
    ordinary=np.arange(start,10)
    candidates=np.flatnonzero(scores.max((1,2))>0)
    if len(candidates):
        v=scores[candidates]
        z=np.concatenate([np.where(v>0,v,-1.),np.zeros((len(v),m,m),'f')],axis=2)
        action=np.array([linear_sum_assignment(q,maximize=True)[1] for q in z])
        kept[candidates,start:]=np.where(action<WIDTH-10,action+10,ordinary)
    return kept

def smooth(t):
    # Project pairwise margins on the space of differences of target scores.
    # Each outsider is linked to every incumbent. Incumbents form a clique.
    # A constant has no effect on the differences.
    x=np.zeros((len(t),WIDTH),'f')
    for j in range(WIDTH):
        x[:,j]=t[:,B==j].sum(1)
        if j<10:x[:,j]-=t[:,A==j].sum(1)
    x[:,:10]/=WIDTH
    x[:,10:]=(x[:,10:]+x[:,:10].sum(1,keepdims=True))/10
    return (x[:,10:,None]-x[:,None,:10]).transpose(0,2,1).reshape(len(t),-1)
def fields(x):
    rank,util,weak,any_a,any_w,sel=expit(x).transpose(2,0,1)
    a=.5*(rank+util)
    gain=any_a*(2*a-1)
    savew=any_w*(1.-2.*weak)
    return dict(active=gain[:,EXTERNAL],weak=savew[:,EXTERNAL],
        supported=(any_a*a+any_w*weak)[:,EXTERNAL],
        sign=(np.sqrt(any_a*any_w)*(2.*sel-1.))[:,EXTERNAL],
        clean=smooth(gain),wide=smooth(savew))

def policies(f,prior):
    a=f['active'];w=f['weak'];s=f['supported']
    # Pooled models share the direct estimate. A disagreement reduces
    # expected benefits and increases the price of measured active losses.
    def contract(price=.12,start=3,penalty=2.,fee=.005,minimum=.002,projection=0.,sign=0.,consent=True):
        x=a+projection*(f['clean']-a)
        y=w+projection*(f['wide']-w)
        score=x+(penalty-1.)*np.minimum(x,0)+price*y+sign*f['sign']-fee
        if consent:score=np.where(((prior['weak']>0)&(w>0))|((a>0)&(prior['active']>0)),score,-1.)
        return assign(np.where(s>minimum,score,-1.),start)
    yield 'primary',contract()
    yield 'tight',contract(.16,4,3.,.009,.006)
    yield 'broad',contract(.3,1,1.5,.002,0.)
    yield 'one',contract(.3,9,1.,.001,0.)
    yield 'demand',contract(.18,3,2.,.005,.025)
    yield 'zero',contract(.0,1,1.,.0004,0.)
    yield 'noreport',contract(.12,3,2.,.005,0.)
    for price in (.04,.08,.16,.28,.45):
        tag=f'p{int(price*100):02d}_'
        yield tag+'basic',contract(price)
        yield tag+'support',contract(price,2,1.,.001,.004)
        yield tag+'free',contract(price,1,1.,.001,0.,consent=False)
        yield tag+'safe',contract(price,2,2.5,.003,0.)
        yield tag+'projection',contract(price,3,2.,.005,.002,.35)
        yield tag+'finish',contract(price,6,2.,.002,0.)
        yield tag+'signed',contract(price,3,1.,.003,.002,0.,.18)
def synthetic():
    q=np.random.default_rng(916).normal(size=(8,WIDTH)).astype('f')
    np.testing.assert_allclose(smooth(q[:,B]-q[:,A]),(q[:,B]-q[:,A])[:,EXTERNAL],atol=2.e-6)
    w=np.full((4,240),-1.)
    w[0,:]=0.
    w[1,72:74]=[8.,7.];w[1,96:98]=[6.,1.]
    w[2,0]=8.;w[3,-1]=1.
    ans=assign(w,3)
    expected=np.tile(np.arange(10),(4,1));expected[1,3:5]=[11,10];expected[3,-1]=33
    np.testing.assert_array_equal(ans,expected)
    np.testing.assert_array_equal(assign(w,9)[:3],expected[[0,0,0]])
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
    prior=signed(BASE/'bCourtB'/p.name,OLD[mode])
    assert prior['jobs']==pins and prior['model']==series and not prior['labels']
    fixed=load(BASE/'bCourtB'/p.with_suffix('.npz').name,prior['issued'],['deck'])
    np.testing.assert_array_equal(deck,fixed['deck'])
    with ThreadPoolExecutor(max_workers=min(4,THREADS))as pool:
        tables=dict(zip(SETS,pool.map(fields,[raw[k] for k in SETS])))
    del raw
    def issue(name):
        out={}
        if name=='pool':
            f={k:(.35*tables['direct'][k]+.40*tables['aligned'][k]+.25*tables['biological'][k])for k in tables['direct']}
        else:
            base=tables[name]
            f={k:.65*base[k]+.35*tables['direct'][k]for k in base}
        for tag,v in policies(f,tables['direct']):
            assert v.shape==(n,10) and np.all(np.diff(np.sort(v,axis=1),axis=1)>0)
            assert ((v==np.arange(10))|(v>=10)).all()
            assert (v[:,0]==0).all()
            if tag=='primary':assert (v[:,:3]==np.arange(3)).all()
            out[name+'__'+tag]=v
        return out
    result={}
    with ThreadPoolExecutor(max_workers=min(5,THREADS))as pool:
        for s in pool.map(issue,list(SETS)+['pool']):result.update(s)
    pin=save(p.with_suffix('.npz'),deck=deck,q=z['q'],fold=z['fold'],axis=z['axis'],**result)
    rec=note(p,dict(issued=pin,policies=list(result),jobs=pins,plan=sha(SAFE),input=OLD[mode],
                    code=sha(__file__),version=ORDERS,mode=mode,labels=False,job=os.environ['PBS_JOBID']))
    log('EXCHANGES',mode,len(result),rec)
if __name__=='__main__':
    synthetic()
    run(*sys.argv[1:3],['ind','joint'][int(sys.argv[3])-1])
