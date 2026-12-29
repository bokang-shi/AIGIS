"""Seal conditional admission policies before outcome-based comparisons."""
from pathlib import Path
import sys,os,time
import numpy as np
from scipy.special import expit
from concurrent.futures import ThreadPoolExecutor
import exchange_fit22 as learn
from exchange_fit22 import BASE,MODELS,THREADS,PLAN,ORDERS,HEADS,VIEWS,WIDTH,sha,save,note,log,load,signed,roster

def collect(bank,series,mode,k):
    source,info=learn.manifest(bank,k,mode)
    src=BASE/series/mode/f'role{k}'
    mark=sha(src/'verified.json')
    d=signed(src/'verified.json',mark)
    assert d['inputs']==ORDERS and d['plan']==sha(PLAN)and d['source']==source
    assert d['group_disjoint']and not d['held_labels']and d['code']==sha(learn.__file__)
    pack=load(BASE/bank/f'role{k}'/(mode+'.npz'),info['pool'])
    ids=pack['ids'];q=pack['q']
    rows=np.zeros(len(q),'i1')
    arr={key:np.empty((len(q),WIDTH,len(HEADS)),'f')for key in VIEWS}
    for j in range(4):
        f=src/f'part{j}';c=signed(f/'verified.json',d['parts'][str(j)])
        p=c['setup']
        assert not p['group_overlap']and not p['receiving_labels']
        assert p['role']==k and p['mode']==mode and p['offer']==source
        proof=load(f/'scores.npz',c['scores'])
        active=np.searchsorted(q,proof['q'])
        np.testing.assert_array_equal(proof['q'],q[active])
        np.testing.assert_array_equal(ids[active],proof['ids'])
        assert p['test_rows']==learn.seal(q[active])
        rows[active]+=1
        for view in VIEWS:
            for mid,name in enumerate(HEADS):
                key=view+'__'+name
                spec=c['models'][key]
                path=MODELS/series/mode/f'role{k}'/f'part{j}'/(key+'.txt')
                assert sha(path)==spec['model']and spec['rounds']>0
                arr[view][active,:,mid]=proof[key]
    assert (rows==1).all()and all(np.isfinite(x).all()for x in arr.values())
    return ids,q,arr,dict(offers=source,fit=mark)

def policies(x):
    a,b,s,u,n=expit(x).transpose(2,0,1)
    pos=.43*a+.32*u+.25*b*s
    neg=.60*n+.40*b*(1-s)
    old=np.minimum(11,np.arange(1,WIDTH+1))[None,:]
    inside=old<=10
    prior=np.log(11./old)
    base=np.broadcast_to(np.arange(10),(len(a),10))
    row=np.arange(len(a))
    def protect(value,start,only=False):
        updated=base.copy()
        stop=10 if only else WIDTH
        updated[:,start:]=start+np.argsort(-value[:,start:stop],axis=1,kind='stable')[:,:10-start]
        return updated
    # Absolute expected returns before and after admission carry different costs.
    mass=pos-.15*neg
    for name,val in [('active',pos),('expected',mass),('sign',pos-.50*neg),
                     ('balanced',np.log(pos+.0005)-.23*np.log(.03+neg)+.14*s),
                     ('ap',np.log(.0002+u)+.3*s)]:
        yield name+'_all',protect(val,0)
        yield name+'_order',protect(val,1,True)
        yield name+'_tail',protect(val,3)
        yield name+'_tail7',protect(val,7)
    for name,v in [('gain',pos),('risk',mass),('sign',pos-.55*neg)]:
        for start in (1,3,7):
            donor=start+np.argmin(v[:,start:10]-.0001*old[:,start:10],axis=1)
            new=10+np.argmax(v[:,10:],axis=1)
            i=row,donor;j=row,new
            delta=v[j]-v[i]
            for suffix,accept in [
                ('likely', (delta>.01)&(pos[j]>.03)),
                ('clear', (delta>.045)&(pos[j]>.07)&(s[j]>.69)&(u[j]>u[i])),
                ('switch',(neg[i]>.09)&(neg[j]<neg[i]*.35)&(s[j]>s[i]+.16)&(pos[j]>=pos[i]*.70)),
                ('veto',(neg[i]>.22)&(neg[j]<.02)&(pos[j]+.03>pos[i])),
                ('guard',(delta>.025)&(neg[j]<neg[i]+.002)&(pos[j]>1.2*pos[i])&(s[j]>.70))]:
                res=base.copy()
                res[row[accept],donor[accept]]=new[accept]
                yield name+str(start)+'_'+suffix,res
    for name,v in [('balance',np.log(pos+.0005)-.29*np.log(neg+.03)),('utility',np.log(u+.0004)),
                   ('weak',np.log(pos+.0005)-.66*np.log(neg+.012))]:
        value=v+.75*prior+.35*inside
        yield name+'_prior',protect(value,1)
        yield name+'_prior3',protect(value,3)
        yield name+'_prior7',protect(value,7)
        yield name+'_only',protect(value,1,True)
        candidate=1+np.argmax(value[:,1:3],axis=1)
        i=row,candidate
        allowed=(value[i]>value[:,0]+.4)&(s[i]>.7)&(pos[i]>.15)&(neg[i]<neg[:,0])
        res=base.copy()
        res[allowed,0]=candidate[allowed];res[row[allowed],candidate[allowed]]=0
        yield name+'_leader',res

def run(unit,bank,series,mode):
    # No annotations loaded by this process.
    target=BASE/unit;target.mkdir(exist_ok=True,parents=True)
    p=target/(mode+'.json')
    if p.exists():
        r=signed(p,sha(p));assert r['code']==sha(__file__)and sha(p.with_suffix('.npz'))==r['issued'];return
    z,_=roster()
    indexed=z['target'][:,int(mode=='joint')]
    deck=np.zeros((len(indexed),WIDTH),'i2')
    raw={key:np.full((len(indexed),WIDTH,len(HEADS)),np.nan,'f')for key in VIEWS}
    stamps={}
    for k in range(4):
        ids,q,arr,proof=collect(bank,series,mode,k)
        hold=z['fold']==k
        np.testing.assert_array_equal(q,z['q'][hold])
        np.testing.assert_array_equal(indexed[hold],ids[:,:10])
        deck[hold]=ids
        stamps[str(k)]=proof
        for name,x in arr.items():raw[name][hold]=x
    assert np.isin(deck,z['axis']).all()and(np.diff(np.sort(deck,1),axis=1)>0).all()
    def issue(name):
        records={}
        for a,b in policies(raw[name]):
            assert b.shape==(len(deck),10)and b.min()>=0 and b.max()<WIDTH and(np.diff(np.sort(b,1),axis=1)>0).all()
            records[name+'__'+a]=b.astype('u1')
        return records
    result={}
    with ThreadPoolExecutor(max_workers=4)as pool:
        for r in pool.map(issue,raw):result.update(r)
    pin=save(p.with_suffix('.npz'),deck=deck,q=z['q'],fold=z['fold'],axis=z['axis'],**result)
    receipt=note(p,dict(issued=pin,policies=list(result),model=series,source=bank,plan=sha(PLAN),jobs=stamps,
      code=sha(__file__),version=ORDERS,mode=mode,labels=False,job=os.environ['PBS_JOBID']))
    log('ISSUED',mode,len(result),receipt)
if __name__=='__main__':run(*sys.argv[1:4],['ind','joint'][int(sys.argv[4])-1])
