"""Exact unlabelled molecular neighbourhoods on the three reviewed annual cohorts."""
from pathlib import Path
import ctypes,sys,time,subprocess,os,json
import numpy as np
from risk22 import ROOT,SCR,HOME,THREADS,original,log,read,receipt,save,sha
from compare22 import SET,historical,pin
from support22 import stamp
PLAN=Path(__file__).with_name('SERIES.md')
LIB=Path(__file__).with_name('series22.cpp')
REG='1ce1d167b43c87f46d998c604ad4e750bcf2174d20d1e421e6c002e7ce7710df'
PRINT='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
K=32
def kernels(fp,group,owner,build):
    n=len(fp);output=np.empty((n,3,K),'i4');sim=np.empty(output.shape,'f')
    assert fp.flags.c_contiguous and fp.dtype==np.uint8 and fp.shape==(n,5,256)
    assert group.shape==owner.shape==(n,)and group.dtype==owner.dtype==np.int32
    build.mkdir(exist_ok=True,parents=True)
    obj=build/'series.so'
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-march=native','-fPIC','-shared',str(LIB),'-o',str(obj)],check=True)
    op=ctypes.CDLL(str(obj)).neighbours
    op.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5
    op.restype=ctypes.c_int
    assert op(n,*(x.ctypes.data for x in (fp,owner,group,output,sim)))==0
    assert output.min()>=0 and output.max()<n
    assert np.all(np.diff(np.sort(output,axis=-1),axis=-1)>0)
    assert (owner[output]!=owner[:,None,None]).all()and(group[output[:,2]]==group[:,None]).all()
    assert np.isfinite(sim).all() and sim.min()>=0 and sim.max()<=1.00001
    assert (np.diff(sim,axis=-1)<=0).all()
    count=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1)
    numbers=count[fp].sum(2)
    for i in np.unique(np.linspace(0,n-1,6,dtype=int)):
        q=count[fp&fp[i]].sum(2)
        s=q/np.maximum(1,numbers+numbers[i]-q)
        avg=.70*s.mean(1)+.16*s.min(1)+.14*s.max(1)
        for j,value in enumerate((avg,s[:,0],avg)):
            ok=owner!=owner[i]
            if j==2:ok&=group==group[i]
            np.testing.assert_allclose(sim[i,j],value[output[i,j]],atol=4.e-7)
            np.testing.assert_allclose(sim[i,j],-np.sort(-value[ok])[:K],atol=4.e-7)
    return output,sim
def run(unit,year):
    start=time.monotonic()
    base=ROOT/unit;p=base/f'{year}.json'
    plan=dict(year=year,registry=REG,prints=PRINT,inputs=SET,source=sha(__file__),
              program=sha(LIB),protocol=sha(PLAN),labels=False,degree=K)
    if p.exists():
        prev=pin(p,sha(p))
        assert prev['plan']==plan and prev['graph']==sha(p.with_suffix('.npz'));return
    h=historical()
    reg=Path(os.environ['XIX'])/'workstation/transfer/arrival_a'
    d=pin(reg/'registration.json',REG)
    assert not d['later_labels'] and d['inputs']['molecule']==PRINT and not any(d['overlap'].values())
    file=reg/'registration.npz'
    assert sha(file)==d['sha256']
    z=original(year,-1)
    ids=h.row[h.year==year]
    np.testing.assert_array_equal(z.row,ids)
    assert np.unique(ids).size==len(ids)
    with np.load(file,allow_pickle=False)as f:
        assert np.all(f['era'][ids]==0)and np.all(f['year_first'][ids]==year)
        assert np.all(f['first_seen'][ids]==year)
        idx=f['ligand'][ids]
    path=Path(os.environ['XVIII'])/'inputs/training/prints.npy'
    assert sha(path)==PRINT
    a=np.load(path,mmap_mode='r',allow_pickle=False)
    fp=np.ascontiguousarray(a[idx])
    assert fp.any(axis=(1,2)).all()
    check=np.unpackbits(fp,axis=2).mean(axis=2,dtype='f')
    np.testing.assert_allclose(check,z.summary[:,:5],rtol=1.e-5,atol=.00051)
    owner=np.unique(fp.reshape(len(fp),-1).view('V1280').ravel(),return_inverse=True)[1].ravel().astype('i4')
    n=len(fp);rng=np.random.default_rng(757040+year)
    group=(rng.permutation(n)%max(1,n//96)).astype('i4')
    log('GRAPH',unit,year,n,len(np.unique(owner)),round(time.monotonic()-start,2))
    nbr,sim=kernels(fp,group,owner,Path(os.environ['TMPDIR']))
    # Conjugate the entire weighted graph by a random reassignment. Preserve graph
    # topology. Exclude accidental collisions between identical owners after the move.
    for _ in range(1024):
        order=rng.permutation(n)
        alt=order[nbr[np.argsort(order),0]]
        if (owner[alt]!=owner[:,None]).all():break
    else:raise RuntimeError('reassignment collision')
    assert np.array_equal(np.sort(np.bincount(alt.ravel(),minlength=n)),
                          np.sort(np.bincount(nbr[:,0].ravel(),minlength=n)))
    h1=save(p.with_suffix('.npz'),True,row=ids,owner=owner,group=group,nbr=nbr,sim=sim,move=order,reshuffle=alt)
    signed=receipt(p,dict(plan=plan,graph=h1,fp=stamp(fp),clock=z.stamp,n=n,owners=len(np.unique(owner)),
                           groups=len(np.unique(group)),median=np.median(sim[:,:,0],axis=0).tolist(),
                           release=os.environ['REL'],job=os.environ['PBS_JOBID'],seconds=time.monotonic()-start))
    log('GRAPH-SEALED',unit,year,signed)
if __name__=='__main__':run(sys.argv[1],2020+int(sys.argv[2]))
