"""Seal Independent Prediction slate choices and then grade paired outcomes."""
from deck20 import H,ROOT,sha,source,pin
import numpy as np
from scipy.special import expit,softmax,log_expit
from pathlib import Path
from types import SimpleNamespace as NS
import sys,json,gc,os
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
OUT=H/'results/ranking/slate_a'
MODEL=H/'models/ranking/slate_a'
STAMP='9c726e54bec1017a7b04a8e8b44b13943af6509e144d27dec5ad2267c8bfe5a6'
FORMER='c922bef4ea7482db64de268003f1bb8fb13ae74440f67471732521b17c5d3a97'
MIX='d0ef99ac321bb0b05def64c6a67aeb2d146a39350ad18be770d0f663a008a26c'
ARMS=['local','slate','ap','mapped','sham','geometry']
FITS=[411287,656933,808331]
def roles(k,seed,q,ids):
    a=OUT/f'k{k}_{seed}.json';h=json.loads(a.read_text())
    assert sorted(h)==sorted(ARMS)
    out={};logs=[]
    for name in ARMS:
        path=OUT/f'k{k}_{name}_{seed}'
        x=json.loads(pin(path/'record.json',h[name]).read_text())
        p=x['plan']
        assert p['protocol']==STAMP and p['outer']==k and p['seed']==seed and p['architecture']==name
        assert not p['query_labels'] and len(x['curve'])==p['epochs']==13 and x['test_count']==len(q)
        assert p['file']=={f:sha(HERE/f)for f in ('play20.py','deck20.py','slate20.py')}
        pin(MODEL/(path.name+'.pt'),x['model'])
        with np.load(pin(path/'scores.npz',x['predictions']))as z:
            assert np.array_equal(z['q'],q)and np.array_equal(z['ids'],ids)
            v=z['logits']
        assert v.shape==(len(q),2117,4)and np.isfinite(v).all()
        out[name]=v
        logs.append(dict(k=k,seed=seed,name=name,epochs=p['epochs'],record=h[name],model=x['model'],
                    scores=x['predictions'],drift=x['drift'],loss_start=x['curve'][0][0],loss_end=x['curve'][-1][0]))
    return out,logs
def table(x):
    a,b,s,c=np.moveaxis(x.astype('f'),-1,0)
    u=(a*.72+(c+log_expit(s))*.28)
    return NS(direct=a,score=u,sign=s,exposure=b,mass=c+log_expit(s))
def reference(raw):
    a,b,s,c=np.moveaxis(raw.astype('f'),-1,0)
    p=.5*(expit(a)+expit(b)*expit(s))
    return NS(direct=a,sign=s,score=np.log(p.clip(1.e-7))-np.log((1.-p).clip(1.e-7)),sort=c,exposure=b)
def force(order,ids):
    pos=np.searchsorted(ids,order)
    assert np.array_equal(ids[pos],order)
    return pos
def proposed(score):
    return np.argsort(-score,axis=1,kind='stable')[:,:10]
def challenge(entry,z,refs,base):
    r=np.arange(len(entry))
    # The exchange budget is shared across potential places. One challenger per query.
    free=np.ones_like(z.score,bool);free[r[:,None],entry]=False
    # Target-level votes, weighted for both marginal and conditional evidence.
    a=softmax(z.score,axis=1);b=softmax(base.score,axis=1)
    risk=(1.-expit(z.sign))*softmax(z.exposure,axis=1)
    def trade(lo,agreed):
        best=np.zeros(len(entry));who=np.zeros_like(r);slot=who.copy()
        for t in range(lo,10):
            current=entry[:,t]
            # No query references any other row in the batch.
            def own(x):return x[r,current,None]
            ok=free&(z.score>own(z.score))&(z.sign>own(z.sign))&(base.score>own(base.score))
            if agreed:
                ok&=(base.sign>own(base.sign))&(base.sort>own(base.sort))
                for other in refs:
                    ok&=(other.direct>own(other.direct))&(other.mass>own(other.mass))
            net=.55*(a-own(a))+.45*(b-own(b))-.28*np.maximum(0,risk-own(risk))
            net[~ok]=-np.inf
            j=net.argmax(1);delta=net[r,j]/(t+1)
            keep=delta>best
            who[keep]=j[keep];slot[keep]=t;best[keep]=delta[keep]
        v=entry.copy();eligible=r[best>0]
        v[eligible,slot[eligible]]=who[eligible];return v
    # Restricted leader contest. The same two directional changes must be independently backed.
    choice=entry.copy()
    best=np.zeros(len(entry));match=np.zeros_like(r)
    for t in range(1,4):
        new=entry[:,t];lead=entry[:,0]
        def vote(x):return x[r,new]>x[r,lead]
        ok=vote(base.score)&vote(base.sort)&vote(base.sign)&vote(z.score)&vote(z.sign)
        for other in refs:ok&=vote(other.direct)&vote(other.mass)
        gain=(a[r,new]-a[r,lead])*(1.-1./(1+t))
        win=ok&(gain>best);match[win]=t;best[win]=gain[win]
    choice[r,match],choice[:,0]=entry[:,0],entry[r,match]
    tight=trade(1,True)
    index=np.flatnonzero((choice[:,0]!=entry[:,0])&np.all(tight==entry,1))
    both=tight.copy();both[index]=choice[index]
    return dict(leader=choice,late=trade(6,True),all=tight,either=both,liberal=trade(2,False))
def choices(x,trees,entry,ids):
    pred={};data={m:table(np.mean([a[m]for a in x],axis=0,dtype='f'))for m in ARMS}
    base=reference(trees)
    pred['trees']=proposed(base.score)
    for k,t in data.items():pred[k]=proposed(t.direct);pred[k+'_signed']=proposed(t.score)
    for key,models in [('context',['slate','ap']),('connected',['geometry','mapped']),('union',['slate','ap','geometry','mapped'])]:
        refs=[data[j]for j in models]
        consensus=NS(**{col:np.mean([getattr(d,col)for d in refs],axis=0)for col in vars(refs[0])})
        pred[key]=proposed(consensus.score)
        pred[key+'_pooled']=proposed(.45*base.score+.55*consensus.score)
        for name,order in challenge(force(entry,ids),consensus,refs,base).items():pred[key+'__'+name]=order
    for m,v in pred.items():
        assert v.shape==(len(entry),10)and (np.diff(np.sort(v,axis=1),axis=1)>0).all()
    return {m:ids[v]for m,v in pred.items()}
def seal(count):
    u=source();c=u.c
    deck=json.loads(pin(ROOT/'deck.json',STAMP).read_text())
    d=NS(**dict(np.load(pin(ROOT/'shared.npz',deck['common']))));d.eligible=d.ids
    folder=u.store.HOME/'orders'
    h=c.note(folder/'orders.json',FORMER)
    assert not h['labels_opened']and h['additional']==MIX and h['forecast']==u.OLDER
    f='combined__combined_late'
    e=c.read(c.pin(folder/'orders.npz',h['scores']),'q','combined__unchanged',f)
    c.eq(d.q,e['q']);assert c.sig(e[f])==h['signed'][f]
    entry=e[f]
    orders=dict(start=entry,earlier=e['combined__unchanged'],registered=c.anchor()['registered_dominance'][d.q])
    logs=[]
    for k in range(4):
        ix=np.flatnonzero(d.fold==k)
        raw=[]
        for sd in FITS[:count]:
            model,log=roles(k,sd,d.q[ix],d.ids)
            logs.extend(log);raw.append(model)
        tree=u.baseline(k,d)
        assert tuple(u.HEADS)in [('positive','survey','sign','rank'),('positive','report','sign','rank')]
        def generate(i):
            j=slice(i,i+140)
            v=choices([{a:b[j]for a,b in bank.items()}for bank in raw],tree[j],entry[ix[j]],d.ids)
            if i==0:
                first=choices([{a:b[:1]for a,b in bank.items()}for bank in raw],tree[:1],entry[ix[:1]],d.ids)
                for key in first:c.eq(first[key],v[key][:1])
            return ix[j],v
        with ThreadPoolExecutor(6)as pool:
            for pos,bloc in pool.map(generate,range(0,len(ix),140)):
                for key,v in bloc.items():
                    if key not in orders:orders[key]=np.full_like(entry,-1)
                    orders[key][pos]=v
        print('PACKAGED',k,len(orders),flush=True)
        del generate,tree,raw,model;gc.collect()
    assert all(z.shape==entry.shape and z.min()>=0 for z in orders.values())
    dest=OUT/f'review_{count}';dest.mkdir(exist_ok=True)
    data=dest/'orders.npz';np.savez_compressed(data,q=d.q,ids=d.ids,fold=d.fold,**orders)
    record=dict(archive=sha(data),protocol=STAMP,incumbent=FORMER,study=sha(Path(__file__)),
                seeds=FITS[:count],models=logs,labels=False,arms=list(orders))
    return c.save(dest/'sealed.json',record)
def review(count,stamp):
    u=source();c=u.c
    sys.path.insert(1,str(HERE.parent/'admission'))
    import paired_assess20 as b
    dest=OUT/f'review_{count}'
    h=c.note(dest/'sealed.json',stamp)
    assert h['study']==sha(Path(__file__))and not h['labels']and len(h['models'])==count*24
    records=c.read(c.pin(dest/'orders.npz',h['archive']))
    q=records.pop('q');ids=records.pop('ids');fold=records.pop('fold')
    c.eq(q,np.delete(np.arange(18324),15874))
    survey=b.bank();c.eq(survey.fold[q],fold);c.eq(np.flatnonzero(survey.ok),ids)
    old=c.anchor()['registered_dominance']
    def full(order):
        z=old.copy();z[q]=order
        return b.values(survey,survey.q,z)
    cache={n:full(o)for n,o in records.items()}
    assert abs(cache['start'].ap[survey.n>0].mean()-.771350058)<1e-8
    assert abs(cache['earlier'].ap[survey.n>0].mean()-.770771663)<1e-8
    scores=[];effects=[];splits=[]
    for name,values in cache.items():
        scores.append(b.compare(survey,survey.q,values,cache['start'],name,'start','whole'))
        refs=['registered','earlier'] if '__'in name or name=='start' else ['local','trees']
        if name in ('mapped','geometry','ap','slate'):refs+=['sham','ap','slate']
        for ref in dict.fromkeys(refs):
            if name!=ref:
                effects.append(b.compare(survey,q,b.values(survey,q,records[name]),b.values(survey,q,records[ref]),name,ref,'late'))
        for k in range(4):
            m=fold==k;s=q[m]
            splits.append(b.compare(survey,s,b.values(survey,s,records[name][m]),
                                     b.values(survey,s,records['start'][m]),name,'start','fold'+str(k)))
    paths=[]
    for key,v in [('whole',scores),('late',effects),('splits',splits),('fits',h['models'])]:
        path=dest/(key+'.tsv');b.table(path,v);paths.append(path)
    paths.append(dest/'sealed.json')
    print('SIGNED',c.save(dest/'signed.json',{p.name:sha(p)for p in paths}),flush=True)
if __name__=='__main__':
    n=int(sys.argv[1]);assert n in (1,3)
    with threadpool_limits(1):
        mark=seal(n)if len(sys.argv)==2 else sys.argv[2]
        print('SEALED',mark,flush=True)
        review(n,mark)
