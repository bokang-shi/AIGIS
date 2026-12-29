"""Repeat the temporal library experiment over new unlabelled partitions.

Eight matched roster designs per seed. Random layouts, deliberately coherent
chemistry and dilution by additional random 16-member chemistry blocks.
"""
from pathlib import Path
import ctypes as ct
import os,sys,numpy as np,time,json,subprocess
import graph22 as g
import vote22 as v
from graph22 import THREADS,N,PUBLIC,OUT,SCR,sha,write,ptr
BASE=['XIX_recovery','hybrid_certain_selective','ppb3_mean','ppb3_max','ppb4_max','balanced']
METHOD=['mean12','similarity12','nearest','consensus']
SELECT=[v.METHODS.index(k)for k in METHOD]
L=g.L[2:]
CPP=Path(__file__).with_name('supplied22.cpp')
def setup():
    assert sha(v.CPP)=='b269a7bb04c69e45e13a222dfa18d747eb8be34c1617f23b4546e407b7e60a3a'
    z=g.prepare()
    with np.load(PUBLIC)as f:x=np.ascontiguousarray(f['x'])
    owners=z['owner']
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
    count=np.ascontiguousarray(bits[x].sum(2,dtype='i4'))
    tmp=Path(os.environ['TMPDIR'])/'subgraph.so'
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp','-fPIC','-shared',str(CPP),'-o',str(tmp)],check=True)
    lib=ct.CDLL(str(tmp))
    lib.subgraph.argtypes=[ct.c_int]*3+[ct.c_void_p]*9
    lib.subgraph.restype=None
    seeds=g.engine();elect=v.engine()
    return z,x,count,lib,seeds,elect

def build(z,x,count,lib,seeds,seed):
    rng=np.random.default_rng(seed)
    owners=z['owner']
    clean=z['clean'].astype('i4')
    ix=np.flatnonzero(clean)
    _,j,back=np.unique(owners[ix],return_index=True,return_inverse=True)
    speaker=ix[j].astype('i4')
    m=len(speaker)
    assert m==107029
    pivot=rng.choice(np.sort(speaker),1792,replace=False).astype('i4')
    labels=np.empty((N,3),'i4');near=np.empty((N,3),'f4')
    seeds.cluster(N,len(pivot),THREADS,*ptr(x,count,pivot,labels,near))
    related=np.argsort(np.lexsort((speaker,-near[speaker,0],labels[speaker,2],labels[speaker,1],labels[speaker,0])))
    mixed=rng.permutation((m+15)//16)[related//16]
    random=rng.permutation(m)
    family=[random//n for n in (16,128,1024)]+[related//n for n in (16,128,1024)]+[mixed//8,mixed//64]
    start=np.zeros((N,len(family)),'i4');end=np.zeros_like(start)
    packed=[];off=0
    assignment=np.full_like(start,-1)
    for k,idx in enumerate(family):
        order=np.lexsort((speaker,idx))
        who=speaker[order]
        edge=np.r_[0,np.cumsum(np.bincount(idx))]+off
        membership=idx[back.ravel()]
        start[ix,k]=edge[membership];end[ix,k]=edge[membership+1]
        assignment[ix,k]=membership
        assert np.all((idx[order][1:]>idx[order][:-1])|(who[1:]>who[:-1]))
        packed.append(who);off+=len(who)
    members=np.concatenate(packed)
    addr=np.full((N,len(family),32),-1,'i4')
    weight=np.zeros_like(addr,dtype='f4')
    args=[N,len(family),THREADS,*ptr(x,count,clean,owners,members,start,end,addr,weight)]
    assert len(args)==len(lib.subgraph.argtypes)
    lib.subgraph(*args)
    # Recompute all candidate similarities for independently selected contacts.
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('i4')
    assert (weight[ix,:,0]>0).mean()>.99 and np.isfinite(weight).all()
    for i in rng.choice(ix,9,replace=False):
        for j in range(len(family)):
            block=members[start[i,j]:end[i,j]]
            block=block[owners[block]!=owners[i]]
            score=np.zeros(len(block))
            for col,beta in enumerate(g.WEIGHT):
                overlap=bits[x[block,col]&x[i,col]].sum(axis=1)
                score+=beta*overlap/np.maximum(1,count[block,col]+count[i,col]-overlap)
            picked=addr[i,j,:min(32,len(block))]
            np.testing.assert_allclose(weight[i,j,:len(picked)],np.sort(score)[::-1][:32],atol=3.e-7)
            np.testing.assert_allclose(weight[i,j,:len(picked)],score[np.searchsorted(block,picked)],atol=3.e-7)
    assert not np.any((addr>=0)&(owners[addr]==owners[:,None,None]))
    assert ((addr>=0).sum(2)==np.clip(end-start-1,0,32)).all()
    assert (np.diff(weight,axis=2)<=0).all()
    for i in range(len(family)):
        r=addr[:,i]
        assert not ((r>=0)&(assignment[r,i]!=assignment[:,i,None])).any()
    assert ((assignment[ix,3]//8)==assignment[ix,4]).all()
    before=weight[ix,3,0]
    added=[float((weight[ix,j,0]>before+1.e-6).mean())for j in (6,7)]
    assert (weight[ix,6,0]+1.e-6>=before).all()and(weight[ix,7,0]+1.e-6>=before).all()
    return addr,weight,assignment,added

def run(label,seeds):
    z,x,c,lib,pivots,elect=setup()
    names=z['names'].tolist()
    for seed in seeds:
        dest=OUT/label/str(seed)
        scratch=SCR/label/str(seed)
        scratch.mkdir(exist_ok=True,parents=True)
        doc=dest/'issued.json'
        if doc.exists():
            q=json.loads(doc.read_bytes())
            assert q['code']==sha(Path(__file__)) and all(sha(scratch/k)==m for k,m in q['files'].items())
            continue
        start=time.monotonic()
        addr,w,layout,mixed=build(z,x,c,lib,pivots,seed)
        print('GRAPH',seed,mixed,round(time.monotonic()-start,1),flush=True)
        layoutpath=scratch/'layout.npz'
        with layoutpath.open('wb')as f:np.savez_compressed(f,assign=layout,closest=w[:,:,0].copy())
        sig={layoutpath.name:sha(layoutpath)}
        pred=np.empty((N,len(L),len(v.METHODS),10),'i2')
        for base in BASE:
            source=np.ascontiguousarray(z['orders'][:,names.index(base)],dtype='i2')
            elect.cast(N,len(L),THREADS,*ptr(source,addr,w,pred))
            assert pred.min()>=0 and pred.max()<2637
            keep=np.ascontiguousarray(pred[:,:,SELECT])
            assert (np.diff(np.sort(keep,axis=-1),axis=-1)>0).all()
            assert np.array_equal(keep[~z['clean'],0,0],source[~z['clean']])
            path=scratch/(base+'.npy')
            with path.open('wb')as f:np.save(f,keep)
            sig[path.name]=sha(path)
            print('SEALED',seed,base,sig[path.name],flush=True)
        rec=dict(seed=seed,bases=BASE,methods=METHOD,layouts=L,files=sig,code=sha(Path(__file__)),
              engine=sha(v.CPP),subset=sha(CPP),graph=g.GRAPH,menus=g.UPLOAD,seed_model='landmark_1792',
              labels=False,exact_probes=72,avg_similarity=w[z['clean'],:,0].mean(0,dtype='d').tolist(),changed_nearest=mixed,
              seconds=round(time.monotonic()-start,2),job=os.environ['PBS_JOBID'],release=os.environ['REL'])
        write(doc,rec)
        print('REGISTERED',label,seed,sha(doc),rec['seconds'],flush=True)

if __name__=='__main__':
    tag,seeds=sys.argv[1:]
    run(tag,list(map(int,seeds.split(','))))
