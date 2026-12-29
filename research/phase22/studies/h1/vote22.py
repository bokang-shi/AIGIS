"""Apply the same library operators to the ten fixed predictor menus."""
from pathlib import Path
import os,subprocess,sys,json,time,ctypes as ct
import numpy as np
from graph22 import OUT,SCR,HEADER,UPLOAD,GRAPH,THREADS,N,L,sha,write,ptr,prepare

METHODS=['mean12','similarity12','nearest','guarded','corroborated','other_targets','consensus']
CPP=Path(__file__).with_name('elect22.cpp')
INPUT='ad95bc2d70c4aac113a79b6aae5107ca0a883ec697319e8e0818074aece0fc49'

def engine():
    p=Path(os.environ['TMPDIR'])/'elect.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-fPIC','-shared',str(CPP),'-o',str(p)],check=True)
    c=ct.CDLL(str(p))
    c.cast.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
    c.cast.restype=None
    return c

def neighbors(graph):
    r=OUT/graph/'verified.json'
    rec=json.loads(r.read_bytes())
    assert rec['checks']>=80 and rec['kernel']==GRAPH and rec['source']==INPUT and not rec['outcomes']
    p=SCR/graph/'peers.npz';assert sha(p)==rec['asset']
    with np.load(p)as z:
        idx,w,keep=z['idx'],z['weight'],z['clean']
        np.testing.assert_array_equal(z['labels'],L)
    assert idx.dtype==np.int32 and w.dtype==np.float32
    assert idx.shape==w.shape==(N,len(L),32)
    assert idx.max()<N and idx.min()>=-1 and np.all((idx<0)|(keep[idx]==1))
    return idx,w,keep.astype(bool),sha(r)

def validation(order,f,idx,w):
    # Independently count the three fixed rank controls.
    checks=0
    for i in [103,27214,42345,77431,89014]:
        for j in range(len(L)):
            who=idx[i,j,:12]
            valid=who>=0
            if not valid.any():continue
            m=who[valid]
            mass=w[i,j,:len(m)]**2
            old=order[i]
            options=np.r_[old,order[m].ravel()]
            values=np.arange(1.,11.)**-1.2
            for k,weight in enumerate([np.ones(len(m)),mass/mass.sum().clip(min=1.e-7),np.eye(1,len(m))[0]]):
                score=np.bincount(options,weights=np.r_[values,(weight[:,None]*values).ravel()],minlength=2637)
                optimum=np.sort(score)[-10:][::-1]
                np.testing.assert_allclose(score[f[i,j,k]],optimum,atol=5.e-6,rtol=1.e-6)
                checks+=1
    return checks

def run(graph,tag,shards):
    z=prepare()
    names=z['names'].tolist()
    eligible=z['clean']
    index,weight,clean,pin=neighbors(graph)
    np.testing.assert_array_equal(clean,eligible)
    c=engine()
    for name in names[int(os.environ['SLOT'])-1::shards]:
        p=SCR/tag/(name+'.npy')
        p.parent.mkdir(exist_ok=True,parents=True)
        card=OUT/tag/(name+'.json')
        if card.exists():
            h=json.loads(card.read_bytes())
            assert h['issued']==sha(p)and h['code']==sha(Path(__file__))and h['cpp']==sha(CPP)
            continue
        started=time.monotonic()
        source=np.ascontiguousarray(z['orders'][:,names.index(name)],dtype='i2')
        assert source.min()>=0 and source.max()<2637
        out=np.empty((N,len(L),len(METHODS),10),'i2')
        c.cast(N,len(L),THREADS,*ptr(source,index,weight,out))
        assert np.min(out)>=0 and np.max(out)<2637
        assert (np.diff(np.sort(out,axis=-1),axis=-1)>0).all()
        assert (out[~clean]==source[~clean,None,None,:]).all()
        n=validation(source,out,index,weight)
        assert n>=100
        with p.open('wb')as f:np.save(f,out,allow_pickle=False)
        h=dict(base=name,issued=sha(p),code=sha(Path(__file__)),cpp=sha(CPP),input=UPLOAD,graph=pin,
               valid=n,job=os.environ['PBS_JOBID'],labels=False,release=os.environ['REL'],
               shape=out.shape,policies=METHODS,layouts=L,seconds=time.monotonic()-started)
        write(card,h)
        print('ISSUED',name,n,sha(card),round(h['seconds'],1),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
