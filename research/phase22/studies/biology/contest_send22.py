"""Exchange complete forecasts using recorded contacts. No receiving outcomes."""
from pathlib import Path
import sys,time,os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.special import expit,log_expit
from threadpoolctl import threadpool_limits
import contest_fit22 as model
from contest_fit22 import BASE,MODELS,THREADS,sha,signed,note,save,load,log,HEADS,STUDY,METHODS
from join22 import route,LAYOUTS,peer
from signed_join22 import PINS as CONTACT
from signal_issue22 import anchors,FRONTIER,BALANCED
EARLIER='a55e22bdc13b989c130a232e57683e0d2116744c18e25261b4eb064e74d339a5'
PROFILES=['active','contest','penalty','admit','pair','blend','yield','screen']
REFERENCE={'control':'direct__chem__active__active','function':'functional__protein__logit__logit',
           'strong':'annotation__protein__active__logit','oldsingle':'functional__ind__logit__logit'}
REASSIGNED={'matched','moveprotein','moved','placebo'}
def jobs(series,key,k,seed):
    unit=series+str(1+METHODS.index(key)).zfill(2);root=BASE/unit
    d=root/f'role{k}';pin=sha(root/'verified.json')
    info=signed(root/'verified.json',pin)
    assert not info['labels']and info['config']['design']==key
    inputs={str(i):sha(BASE/'bViewsA'/f'view{i}.json')for i in model.DESIGNS[key]}
    assert info['config']==model.config(key,seed,unit,inputs)
    r=signed(d/'verified.json',info['roles'][str(k)])
    assert r['config']==info['config'] and r['role']==k and not r['held_labels']
    for u in HEADS:
        assert sha(MODELS/unit/f'role{k}'/(u+'.txt'))==r['models'][u]['model']
        assert r['models'][u]['rounds']>0
    proof=dict(receipt=pin,source=info['roles'][str(k)],models=[r['models'][u]['model']for u in HEADS],
               scores=r['scores'],rows=r['training']['count'])
    return d,proof
def project(x,axis,active=False):
    assert np.isfinite(x).all()
    j=np.argpartition(-x,111,axis=1)[:,:112]
    # Full stable order including ties at the cut.
    th=np.min(np.take_along_axis(x,j,axis=1),axis=1,keepdims=True)
    where=np.flatnonzero((x>=th).sum(1)>112)
    if len(where):j[where]=np.argsort(-x[where],axis=1,kind='stable')[:,:112]
    j.sort(axis=1)
    y=np.take_along_axis(x,j,axis=1)
    order=np.argsort(-y,axis=1,kind='stable')[:,:10]
    rank=axis[np.take_along_axis(j,order,axis=1)]
    mass=expit(y.astype('d')) if active else np.exp((y-y.max(1,keepdims=True)).astype('d'))
    p=np.zeros_like(x,dtype='f')
    p[np.arange(len(x))[:,None],j]=mass/mass.sum(1,keepdims=True)
    assert np.isfinite(p).all()
    return p,rank.astype('i2')
def generate(raw):
    a,b,c,d,e=raw.astype('f').transpose(2,0,1)
    yield 'active',a
    yield 'contest',b
    yield 'penalty',c
    seen=log_expit(d);sign=log_expit(e)
    hit=log_expit(a)
    yield 'admit',.68*seen+.32*hit+.22*sign
    yield 'pair',.48*hit+.52*(seen+sign)+.48*sign
    v=.27*hit+.25*log_expit(b)+.15*log_expit(c)+.33*(seen+sign)
    yield 'blend',v
    danger=expit(d)*expit(-e)
    yield 'yield',v-2.75*danger
    yield 'screen',v+.65*sign-.18*log_expit(-e)
def profiles(series,key,k,seed,case,axis):
    path,proof=jobs(series,key,k,seed)
    z=load(path/'scores.npz',proof['scores'])
    np.testing.assert_array_equal(z['q'],case);np.testing.assert_array_equal(z['axis'],axis)
    assert tuple(z['heads'])==HEADS
    result={name:project(v,axis,name in ('active','contest','penalty'))for name,v in generate(z['raw'])}
    assert list(result)==PROFILES
    return result,proof
def extra(key):
    if key in ('direct','assay'):return None
    return 'reassign' if key in REASSIGNED else 'protein'
def policies(key):
    for name in PROFILES:
        yield 'ind',name,name
        yield 'chem',name,name
        if extra(key):yield extra(key),name,name
    for x,y in [('active','blend'),('contest','screen'),('admit','screen'),('screen','admit'),
                  ('active','screen'),('pair','contest')]:
        yield 'chem',x,y
        if extra(key):yield extra(key),x,y
def tag(key,g,x,y=None):return '__'.join([key,g,x,x if y is None else y])
def recover(k,layout,case,axis):
    h=signed(BASE/'bSignRA/verified.json',EARLIER)
    a=signed(BASE/'bSignRA/issued.json',h['issued'])
    p=BASE/'bSignJA'/str(k)/(layout+'.json')
    b=signed(p,a['inputs'][f'{layout}_{k}'])
    assert b['role']==k and b['contacts']==CONTACT[k]and not b['labels']
    z=load(p.with_suffix('.npz'),b['orders'],['q','axis','owner','bucket',*REFERENCE.values()])
    np.testing.assert_array_equal(z['q'],case);np.testing.assert_array_equal(z['axis'],axis)
    return z
def send(t,contacts,axis,pack,key):
    result={}
    for g in ('ind','chem',extra(key)):
        if not g:continue
        if g=='ind':
            for p in PROFILES:result[tag(key,g,p)]=pack[p][1]
            continue
        h,j=contacts[g]
        for sender in PROFILES:
            cur=t.advance(pack[sender][0],h,j)
            for graph,x,y in policies(key):
                if g!=graph or sender!=y:continue
                a,r=pack[x]
                out=peer.top(t.mix(a,h.trust,cur),axis)
                out[h.trust==0]=r[h.trust==0]
                result[tag(key,g,x,y)]=out
    return result
def run(unit,series,seed,k):
    dest=BASE/unit/str(k);dest.mkdir(parents=True,exist_ok=True)
    t=peer.transport()
    start=time.monotonic()
    base,q,axis,fold=anchors();case=q[fold==k]
    rec=BASE/'bCurrentA'/str(k)
    ref=signed(rec/'verified.json',CONTACT[k])
    assert not ref['labels']and ref['role']==k
    proof={};cache={}
    for key in METHODS:
        cache[key],proof[key]=profiles(series,key,k,seed,case,axis)
        log('READY',key,k,round(time.monotonic()-start,1))
    for layout in LAYOUTS:
        path=dest/(layout+'.json')
        if path.exists():
            d=signed(path,sha(path))
            assert d['worker']==sha(__file__) and d['proof']==proof and d['orders']==sha(path.with_suffix('.npz'))
            continue
        z=load(rec/(layout+'.npz'),ref['held'][layout]['packet'])
        prev=recover(k,layout,case,axis)
        for field in ('q','owner','bucket'):np.testing.assert_array_equal(z[field],prev[field])
        contacts={}
        for name in ('chem','protein','reassign'):
            h=route(z,t,name);contacts[name]=(h,t.route(h,h))
        orders={tag('prior','saved',label):prev[u]for label,u in REFERENCE.items()}
        with ThreadPoolExecutor(max_workers=min(5,THREADS))as pool:
            for values in pool.map(lambda name:send(t,contacts,axis,cache[name],name),METHODS):
                orders.update(values)
        assert all(np.all(np.diff(np.sort(x,1),axis=1)>0) and x.shape==(len(case),10)for x in orders.values())
        assert len(orders)==len(REFERENCE)+sum(len(list(policies(n)))for n in METHODS)
        a=save(path.with_suffix('.npz'),q=case,axis=axis,owner=z['owner'],bucket=z['bucket'],**orders)
        pin=note(path,dict(orders=a,scope=layout,role=k,contacts=CONTACT[k],earlier=EARLIER,plan=sha(STUDY),
                           worker=sha(__file__),proof=proof,labels=False,policies=sorted(orders),
                           roster=[BALANCED,FRONTIER],job=os.environ['PBS_JOBID']))
        log('SEALED',k,layout,len(orders),pin,round(time.monotonic()-start,1))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])-1)
