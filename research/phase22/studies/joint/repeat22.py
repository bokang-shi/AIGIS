"""Rebuild supplied peer graphs for repeated, response-free library assignments."""
from pathlib import Path
from types import SimpleNamespace as Box
import numpy as np
import sys,os,time,hashlib
import lightgbm as lgb
import crossed22 as c
import live22
import credible22 as z
import response22 as response
from io22 import sha,save,load,signed,note,log,provenance
from combined22 import contacts
PINS=['6f1076f53ff2feb92e97dd061bf9cdd5c1106be40779260a36666edcfa97d25a',
      'f1e671f70637d52704d36141fc280524e9b65ddc122313d3a022f8a08153853c',
      '61fe331e202664e948c0352d9a02e3c802b23cad11b8ba443251eb20a36da04e',
      '8cee0f8d54ded07dcdaee3bb2198d0b29793e30f7b40085c54d81c0c6f93a48d']
REPLAY='974cb6a64d11ec59d897ca2b0b145db2ba79d98009f5b2163952f407b48f35c4'
PLAN=Path(__file__).with_name('REPRESENTATIVE.md')
SEEDS=[39347,107903,197597,256987]
SCHEMES=['hash96','near96','spread96','hash64','hash256','hash512']
TESTS=[('hash96',0)]+[(choice,seed)for choice in SCHEMES for seed in SEEDS]
def parts(source,x,mode,seed):
    old=source.allocate('hash96',x.fp,x.raw,x.neutral,x.clear)
    if seed==0:return old
    reps=old.rep.copy()
    n=len(reps)
    size=int(mode[4:]if not mode.startswith('spread')else mode[6:])
    num=(n+size-1)//size
    stamp=np.array([hashlib.sha256(f'aigis-mix-{seed}:'.encode()+x.fp[j].tobytes()).hexdigest()for j in reps],'S64')
    order=reps[np.argsort(stamp,kind='stable')]
    sizes=np.asarray([len(a)for a in np.array_split(order,num)])
    if not mode.startswith('hash'):order=source.related(x.fp,order,sizes)
    labels=np.arange(n)%num if mode.startswith('spread')else np.repeat(np.arange(num),sizes)
    which=np.full(len(x.fp),-1,'i4')
    which[old.owner[order]]=labels
    bucket=which[old.owner]
    np.testing.assert_array_equal(np.bincount(bucket[reps]),sizes)
    assert bucket.min()==0 and sizes.min()>=48 and sizes.max()<=size
    return Box(rep=reps,sizes=sizes,bucket=bucket,owner=old.owner)
def recreate(s,k,mode,seed):
    prior=signed(c.BASE/'jContactA'/str(k)/'summary.json',PINS[k])
    assert prior['role']==k and not prior['test_labels_used']
    models={}
    for tag in ('move','no_conflict'):
        record=prior['trained'][tag]
        path=c.HOME/'models/joint/jContactA'/str(k)/(tag+'.txt')
        assert sha(path)==record['weights']
        models[tag]=lgb.Booster(model_file=str(path)),record['columns']
    x,head,post,_=s.previous.previous.source('late',k)
    assert x.clear.all()
    parts0=parts(s.schedule,x,mode,seed)
    peers=s.api.peers
    cal=peers.Calibrator(s.auth.ROOT/s.api.MODELS,s.api.BINDING,role=k,threads=1)
    pieces=[]
    for g,n in enumerate(parts0.sizes):
        r=np.flatnonzero(parts0.bucket==g)
        f=Box(fp=x.fp[r],raw=x.raw[r],neutral=x.neutral[r],axis=x.eligible,role=k,
            head={name:y[r]for name,y in head.items()},names=post.names,posterior=post.posterior[r],
            use=x.clear[r],positions=np.arange(len(r)))
        scores=peers.controls.direct(f.head,f.names,f.posterior)
        with s.relay.relay.paired.forecasts.geometry(len(r),compiled=False)as(find,gram):
            context=peers.controls.links.graph(f.fp,f.raw,f.neutral,peers.controls.propose(scores['assigned']),find=find,gram=gram)
        assert len(context.g.reference)==n
        e=peers.descriptors.features(f.fp,scores,context)
        _,amount=peers.shape(e,len(r),cal.estimates(e.traits))
        out=dict(left=r[e.left],right=r[e.right],rank=e.rank,main=amount['reports'][e.left,e.rank].astype('f'))
        for tag,(model,cols)in models.items():
            y=np.ascontiguousarray(e.traits[:,cols],dtype='f')
            out[tag]=model.predict(y,num_threads=1).astype('f')
        pieces.append(out)
    d={name:np.concatenate([v[name]for v in pieces])for name in pieces[0]}
    d.update(q=x.q,bucket=parts0.bucket,owner=parts0.owner)
    np.testing.assert_array_equal(d['bucket'][d['left']],d['bucket'][d['right']])
    assert (d['owner'][d['left']]!=d['owner'][d['right']]).all()
    return d,parts0.sizes
def transmit(t,front,jump,prob,bucket,extended):
    sent=t.advance(prob,front,jump)
    yield 'as_fit',t.mix(prob,front.trust,sent)
    msg=z.compact(sent)
    w=front.trust.astype('f')[:,None]
    near=z.compact(front.op@prob)
    product=np.sqrt(msg*prob)
    agree=product.sum(1,keepdims=True).clip(0.,1.)
    confidence=w*(.48+.52*agree)
    def vote(a,b):return (1.-a)*prob+a*b
    yield 'evidence',vote(confidence,.55*msg+.25*z.normal(product)+.2*near)
    yield 'geometric',vote(w,.7*msg+.30*z.normal(product))
    if extended:
        prior=z.background(prob,bucket,front)
        influence=(.002+msg)/(.002+prior)
        yield 'specific',vote(w,z.normal(msg*influence**.25))
        yield 'select',vote(w,z.normal(msg**1.55))
        yield 'residual',vote(confidence,z.normal((.6*msg+.25*z.normal(product)+.15*near)*influence**.27))
def work(label,slot):
    start=time.monotonic()
    k=(slot-1)%4
    mode,seed=TESTS[(slot-1)//4]
    path=c.BASE/label/f'{slot}.npz'
    assert not path.exists()
    t=c.transport()
    s=live22.stage()
    d,n=recreate(s,k,mode,seed)
    old,pack,_,_=contacts(k,'hash96')
    np.testing.assert_array_equal(old['q'],d['q'])
    if not seed:
        for name,value in d.items():np.testing.assert_array_equal(value,old[name])
    log('GRAPH',slot,k,mode,seed,len(d['q']),len(n),len(d['left']),round(time.monotonic()-start,1))
    supplied,axis=c.molecules(d,k)
    np.testing.assert_array_equal(axis,pack['axis'])
    plus=response.individual(pack['base'],pack)
    for tag,key in [('origin','origin'),('treated','ensemble'),('signal','fusion')]:
        margin=plus[key]
        ids=pack['ids']
        prob=response.distribution(ids,margin,len(axis))
        order=axis[np.take_along_axis(ids,np.argsort(-margin,axis=1,kind='stable')[:,:10],axis=1)]
        supplied[tag]=prob,order
    orders={tag:rec[1] for tag,rec in supplied.items()}
    proof={}
    for graph,items in [('main',['annotated','aligned','permuted','shuffled','origin','direct','assay']),
                        ('move',['permuted','shuffled']),('negative',['treated','signal','origin'])]:
        w=d[graph] if graph!='negative' else d['main']*(.45+.55*d['no_conflict'])
        _,front=next(c.graphs(t,dict(d,main=w)))
        jump=t.route(front,front)
        proof[graph]=dict(supported=int((front.trust>0).sum()),mean=float(front.trust.mean()))
        for tag in items:
            prob,order=supplied[tag]
            for policy,scores in transmit(t,front,jump,prob,d['bucket'],graph=='negative'):
                key=graph+'__'+tag+(''if policy=='as_fit'else '__'+policy)
                val=c.top(scores,axis)
                val[front.trust==0]=order[front.trust==0]
                orders[key]=val
    assert all(np.isin(v,axis).all() and (np.diff(np.sort(v,1),axis=1)>0).all() for v in orders.values())
    checks=0
    if not seed:
        m=signed(c.BASE/'jCredPairs/summary.json',REPLAY)
        source=signed(c.BASE/'jCredPairs/issued.json',m['issued'])
        pin=source['sealed'][mode][k]
        prior=c.BASE/'jCredA'/f'{k}_{mode}.json'
        cnt=signed(prior,pin)
        with np.load(prior.with_suffix('.npz'),allow_pickle=False)as inp:
            assert sha(prior.with_suffix('.npz'))==cnt['packet']
            for tag,value in orders.items():
                if tag in inp:
                    np.testing.assert_array_equal(inp[tag],value)
                    checks+=1
        assert checks>=30
    code=save(path,q=d['q'],bucket=d['bucket'],axis=axis,**orders)
    receipt=note(path.with_suffix('.json'),dict(**provenance(__file__),slot=slot,role=k,mode=mode,seed=seed,
          queries=len(d['q']),sources=PINS[k],owner_count=int(n.sum()),sizes=[int(n.min()),int(n.max())],
          libraries=len(n),checks=checks,edges=len(d['left']),labels=False,distribution=proof,
          packet=code,methods=len(orders),plan=sha(PLAN),seconds=time.monotonic()-start))
    log('SEALED',slot,receipt,checks,round(time.monotonic()-start,1))
if __name__=='__main__':work(sys.argv[1],int(os.environ['SLOT'])+int(sys.argv[2]))
