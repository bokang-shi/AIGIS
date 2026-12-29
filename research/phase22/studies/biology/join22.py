"""Joint Prediction from the molecular and peer refits with full-factor controls."""
import sys,time,os,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import expit
from refit_contact22 import PINS,PLAN,c,OUT,MODEL
import crossed22 as peer
from io22 import sha,signed,save,note,load,log,THREADS
from survey22 import KEYS,source,PROOF
ARMS=[0,1,2,3,4,5,6,7,8,40,41]
LAYOUTS=c.LAYOUTS
GRAPHS=['chem','protein','reassign','both','move','chem_safe','protein_safe',
    'reassign_safe','both_safe','move_safe','uniform','tanimoto']
FACTORS=[('direct','full'),('full.placement','full'),('matched','biology'),
    ('direct','biology'),('direct','augmented'),('augmented.placement','augmented')]
def designs(graph):
    pairs={(KEYS[i],KEYS[i])for i in ARMS}
    if graph in ['chem','protein','reassign','chem_safe','protein_safe','reassign_safe']:
        for a,b in FACTORS:
            pairs.update([(a,b),(b,a)])
    if graph in ['both','move']:
        pairs.update([('null_union','union'),('union','null_union')])
    return sorted(pairs)
def route(d,t,graph):
    distinct,who,ids=np.unique(d['owner'],return_index=True,return_inverse=True)
    ids=ids.ravel().astype('i4')
    r=np.unique(d['right'])
    assert len(r)==len(np.unique(ids[r]))
    who[ids[r]]=r
    links=np.full((len(ids),24),-1,'i4')
    w=np.zeros(links.shape,'d')
    a,b,j=d['left'],d['right'],d['rank']
    assert (j<24).all()and (d['bucket'][a]==d['bucket'][b]).all()
    links[a,j]=b
    assert (links>=0).sum()==len(a)
    w[a,j]=.5 if graph=='uniform'else d[graph].astype('d')
    f=t.transition(ids,who,links,w)
    assert np.all(d['owner']==d['owner'][f.representative])
    return f
def load_molecule(i,k):
    b=source(i)
    f=OUT/b['unit']/'issued.npz'
    a=load(f,b['scores'])
    r=a['fold']==k;q=a['q'][r];axis=a['eligible']
    assert (q!=15874).all()
    x=a['raw'][r].astype('f')
    order=np.argsort(-x,axis=1,kind='stable')[:,:112]
    z=expit(np.take_along_axis(x,order,axis=1).astype('d'))
    m=np.zeros_like(x)
    m[np.arange(len(q))[:,None],order]=(z/z.sum(1,keepdims=True)).astype('f')
    np.testing.assert_allclose(m.sum(1),1.,atol=2.e-7)
    return b['name'],q,axis,m,axis[order[:,:10]],b
def run(k,parent,unit):
    start=time.monotonic()
    t=peer.transport()
    root=OUT/parent/str(k)
    h=sha(root/'verified.json');ref=signed(root/'verified.json',h)
    assert not ref['labels'] and ref['role']==k and ref['source']==PINS[k]
    assert ref['plan']==sha(PLAN) and ref['code']==sha(Path(__file__).with_name('refit_contact22.py'))
    assert ref['trainer']==sha(c.__file__)
    d=OUT/unit/str(k);d.mkdir(parents=True,exist_ok=True)
    m={};rank={};docs={}
    for i in ARMS:
        tag,q,u,mat,y,b=load_molecule(i,k)
        if m:
            np.testing.assert_array_equal(q,case);np.testing.assert_array_equal(u,axis)
        else:case=q;axis=u
        m[tag]=mat;rank[tag]=y;docs[tag]=b
    log('MOLECULES',k,len(m),len(case))
    for layout in LAYOUTS:
        receipt=d/(layout+'.json')
        data=load(root/(layout+'.npz'),ref['held'][layout]['packet'])
        np.testing.assert_array_equal(data['q'],case)
        if receipt.exists():
            rec=signed(receipt,sha(receipt))
            assert rec['molecular']==docs and rec['contacts']==h and rec['worker']==sha(__file__)
            assert rec['orders']==sha(d/(layout+'.npz'))
            continue
        def combine(graph):
            front=route(data,t,graph)
            single=graph in ['uniform','tanimoto']
            jump=None if single else t.route(front,front)
            out={}
            pairs=designs(graph)
            for speaker,p in m.items():
                emit=front.op@p if single else t.advance(p,front,jump)
                for receiver,sender in pairs:
                    if speaker!=sender:continue
                    y=peer.top(t.mix(m[receiver],front.trust,emit),axis)
                    y[front.trust==0]=rank[receiver][front.trust==0]
                    out['__'.join((receiver,graph,speaker))]=y
            assert len(out)==len(pairs)
            return out
        orders=dict(rank)
        with ThreadPoolExecutor(max_workers=min(THREADS,5))as pool:
            for extra in pool.map(combine,GRAPHS):orders.update(extra)
        assert len(orders)==len(ARMS)+sum(len(designs(g))for g in GRAPHS)
        h1=save(d/(layout+'.npz'),q=case,axis=axis,bucket=data['bucket'],owner=data['owner'],**orders)
        record=note(receipt,dict(molecular=docs,contacts=h,scope=layout,role=k,worker=sha(__file__),
            plan=sha(PLAN),labels=False,orders=h1,policies=list(orders),n=len(q),seconds=time.monotonic()-start))
        log('ISSUED',k,layout,len(orders),record,time.monotonic()-start)
if __name__=='__main__':run(int(os.environ['SLOT'])-1,*sys.argv[1:])
