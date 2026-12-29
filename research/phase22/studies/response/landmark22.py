"""Nyström coordinates on five views, choosing and scaling landmarks from history only."""
from pathlib import Path
import os,sys,time,json
from threadpoolctl import threadpool_limits
import numpy as np
import fraction22 as d
from fraction22 import ROOT,SCR,sha,Q,note,log
THREADS=int(os.environ['THREADS'])
PREVIOUS='2db19d5941a050f7e9cc1db96eb09284d6472a1f196aaf2f5899bb86360d410a'
PLAN=Path(__file__).with_name('LANDMARK.md')
def project(bits,anchor,n):
    core=np.unpackbits(bits[anchor],axis=1).astype('f')
    areas=core.sum(1)
    def t(x):
        dot=x@core.T
        return dot/np.maximum(1,x.sum(1)[:,None]+areas[None,:]-dot)
    val,vect=np.linalg.eigh(t(core).astype('d'))
    assert val.min()>-1.e-5 and val[-192]>1.e-6
    width=vect[:,-192:]/np.sqrt(.025+val[-192:])
    raw=np.empty((len(bits),192),'f')
    w=np.ascontiguousarray(width,'f')
    for i in range(0,len(bits),4096):
        sl=slice(i,min(len(bits),i+4096))
        raw[sl]=t(np.unpackbits(bits[sl],axis=1).astype('f'))@w
    mean=raw[:n].astype('d').mean(0);std=raw[:n].astype('d').std(0).clip(.00001)
    z=((raw-mean)/std).clip(-6.,6.).astype('f')
    assert np.isfinite(z).all()
    return z,dict(anchor=bits[anchor],transform=w,center=mean,scale=std,values=val)
def run(inputs,unit):
    start=time.monotonic()
    assert sha(Path(d.__file__))==PREVIOUS
    folder=ROOT/'results/response'/inputs
    receipt=json.loads((folder/'verified.json').read_bytes())
    assert receipt['source']==d.HISTORY and not receipt['held_labels'] and receipt['test_molecules']==Q
    def read(k):
        p=SCR/inputs/(k+'.npy')
        assert sha(p)==receipt['arrays'][k]
        return np.load(p,allow_pickle=False)
    fp=read('x')
    bank=np.unique(read('m'));n=receipt['train_molecules']
    assert bank[-1]<n and fp.shape==(n+Q,5,256)and fp.dtype==np.uint8
    source=SCR/unit;source.mkdir(exist_ok=True,parents=True)
    root=ROOT/'results/response'/unit;root.mkdir(exist_ok=True,parents=True)
    assert not (root/'verified.json').exists()
    items=[]
    for j in range(5):
        anchor=np.random.default_rng(1598027+91*j).choice(bank,768,replace=False)
        p=root/f'view{j}.npz';q=source/f'view{j}.npy'
        plan=source/f'view{j}.json'
        if plan.is_file():
            card=json.loads(plan.read_bytes())
            assert card['worker']==sha(Path(__file__))and sha(p)==card['transform']and sha(q)==card['coordinates']
        else:
            mat,params=project(fp[:,j],anchor,n)
            with p.open('wb')as stream:np.savez(stream,**params,selected=anchor)
            with q.open('wb')as stream:np.save(stream,mat)
            card=dict(worker=sha(Path(__file__)),transform=sha(p),coordinates=sha(q),rank=mat.shape[1],view=j)
            note(plan,card)
        items.append(card)
        log('VIEW',j,round(time.monotonic()-start,2))
    h=note(root/'verified.json',dict(worker=sha(Path(__file__)),plan=sha(PLAN),history=sha(folder/'verified.json'),
           fit=int(len(bank)),molecules=n,queries=Q,views=items,labels=False,job=os.environ['PBS_JOBID']))
    log('READY',h)
if __name__=='__main__':
    with threadpool_limits(THREADS,user_api='blas'):run(*sys.argv[1:])
