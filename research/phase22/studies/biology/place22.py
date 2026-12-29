"""Blocked receptor assignments with matched re-fitting, chemical peer transport and restart."""
from pathlib import Path
import os,sys,time,gc,multiprocessing as mp
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import fit_grid22 as f
from cohort22 import BASE,MODELS,FAST,THREADS,N,T,package,load,save,sha,signed,note,log
from survey22 import PINS,source,KEYS
from join22 import route,peer
from signed_join22 import PINS as CONTACT
PLAN=Path(__file__).with_name('ASSIGNMENT.md')
BANK='68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'
DRAWS=32
BLOCKS=('support','family_support')
GRAPHS=(36,7)
def assignment(eligible,block,draw):
    p=np.arange(T,dtype='i4')
    if block=='original':
        assert draw==0
        return p
    assert block in BLOCKS and 0<=draw<DRAWS
    f=Path(os.environ['BEN'])/'inputs/bank_later.npz'
    d=load(f,BANK,['family','support','ok'])
    np.testing.assert_array_equal(np.flatnonzero(d['ok']),eligible)
    support=d['support'][eligible];family=d['family'][eligible]
    tag=np.array([u+'_'+v for u,v in zip(support,family)])if block=='family_support'else support
    rng=np.random.default_rng(np.random.SeedSequence([872011,draw,1+BLOCKS.index(block)]))
    for val in sorted(set(tag)):
        loc=np.flatnonzero(tag==val)
        p[loc]=rng.permutation(loc)
    np.testing.assert_array_equal(tag,tag[p])
    np.testing.assert_array_equal(np.sort(p),np.arange(T))
    return p
def jobs(slot):
    if slot==0:
        for g in GRAPHS:yield g,'original',0
        return
    assert 1<=slot<=16
    for i in range(2):
        draw=2*(slot-1)+i
        for block in BLOCKS:
            for g in GRAPHS:yield g,block,draw
def label(root,g,block,draw):return f'{root}/{block}_{draw:02d}_{KEYS[g]}'
def contacts(data):
    views=[]
    t=peer.transport()
    for k in range(4):
        root=BASE/'bCurrentA'/str(k)
        r=signed(root/'verified.json',CONTACT[k])
        assert not r['labels'] and r['role']==k
        d=load(root/'official.npz',r['held']['official']['packet'])
        held=np.flatnonzero(data['fold']==k)
        np.testing.assert_array_equal(data['q'][held],d['q'])
        e=route(d,t,'chem')
        views.append((held,e,t.route(e,e)))
    return t,views
def speak(views,order,values,axis):
    joint=np.empty((len(order),10),'i2')
    t,links=views
    for which,e,j in links:
        x=np.zeros((len(which),T),'f')
        s=expit(values[which].astype('d'))
        x[np.arange(len(which))[:,None],order[which]]=(s/s.sum(1,keepdims=True)).astype('f')
        out=peer.top(t.mix(x,e.trust,t.advance(x,e,j)),axis)
        no=e.trust==0
        out[no]=axis[order[which[no],:10]]
        joint[which]=out
    return joint
def setup():
    assert THREADS>=4 and not THREADS%4
    f.p=package();f.workers=THREADS//4
    frame=signed(BASE/'bFrameA/verified.json',PINS[0])
    gram=signed(BASE/'bGramA/verified.json',PINS[1])
    assert not frame['labels']and not gram['labels']
    f.data=load(BASE/'bFrameA/indices.npz',frame['indices'])
    axis=load(BASE/'bGramA/axis.npz',gram['axis'])
    np.testing.assert_array_equal(axis['axis'],f.data['eligible'])
    p=FAST/'bFrameA/base.npy';assert sha(p)==frame['derived']
    f.direct=np.load(p,mmap_mode='r',allow_pickle=False)
    return axis,gram,contacts(f.data)
def refit(root,setup,job):
    start=time.monotonic();index,block,draw=job
    axis,gram,views=setup
    g=KEYS[index];unit=label(root,*job);dst=BASE/unit
    dst.mkdir(exist_ok=True,parents=True);seal=dst/'verified.json'
    base=source(index)
    mapping=assignment(axis['axis'],block,draw)
    config=dict(worker=sha(__file__),method=sha(f.__file__),plan=sha(PLAN),forecast=base['receipt'],
        receptor=g,block=block,draw=draw,bank=BANK,kept=int((mapping==np.arange(T)).sum()),contacts=CONTACT,
        data=PINS,permutation=f.p.c.sig(mapping))
    if seal.exists():
        doc=signed(seal,sha(seal))
        assert doc['setup']==config and not doc['labels']and doc['orders']==sha(dst/'orders.npz')
        for k in range(4):assert sha(MODELS/unit/f'role{k}.txt')==doc['folds'][str(k)]['model']
        log('RECOVERED',unit);return
    f.name=g+'.placement';f.unit=unit
    f.extra=f.prepare(f.name,f.p,dict(axis,placement=mapping),gram)
    y=np.empty((N,T),'f2');folds={}
    with mp.get_context('fork').Pool(4)as pool:
        for ix,z,d in pool.imap_unordered(f.fit,list(range(4))):
            np.testing.assert_array_equal(ix,np.flatnonzero(f.data['fold']==d['role']))
            y[ix]=z;folds[d['role']]=d
    assert len(folds)==4 and np.isfinite(y).all()
    del f.extra
    if block=='original':
        prior=load(BASE/base['unit']/'issued.npz',base['scores'],['raw'])
        np.testing.assert_array_equal(y,prior['raw'])
    order=np.empty((N,112),'i2')
    for j in range(0,N,320):
        sl=slice(j,min(j+320,N))
        order[sl]=np.argsort(-y[sl].astype('f'),axis=1,kind='stable')[:,:112]
    values=np.take_along_axis(y,order,1)
    joint=speak(views,order,values,axis['axis'])
    h=save(dst/'orders.npz',q=f.data['q'],axis=axis['axis'],fold=f.data['fold'],permutation=mapping,
           order=order,values=values,joint=joint)
    stamp=f.p.c.save(seal,dict(setup=config,labels=False,orders=h,folds=folds,dense=f.p.c.sig(y)))
    log('READY',unit,stamp,config['kept'],round(time.monotonic()-start,2))
def run(root,slot):
    z=setup()
    for job in jobs(slot):
        refit(root,z,job)
        gc.collect()
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(sys.argv[1],int(sys.argv[2]))
