"""Independent chemical context and dose estimation for two separate development studies."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,os,time
import numpy as np
from scipy.sparse import csr_matrix,vstack
from threadpoolctl import threadpool_limits
import similar22 as sim
from similar22 import sha,load,log,note,save,signed,THREADS,SCR,ROOT,PLAN,SLOTS
for sub in ['kinase','choice']:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/sub))
from latent_issue22 import prepare,AXES,REQUESTS,BASE,TEMP,votes
import examples22 as ex
from types import SimpleNamespace as Box
CHOICE=396
def h6():
    q,t,idx,anchors=prepare()
    d=sim.pt.g.load(sim.pt.g.PREV/'inputs/choiceLandmark/history.npz',sim.pt.HIST,['count','lane','sign','deci','query'])
    np.testing.assert_array_equal(d['query'],q)
    lane=d['lane'].astype('i8')
    inv=np.full(2637,-1,'i4');inv[t]=np.arange(len(t))
    target=inv[lane%2637]
    keep=target>=0
    z=np.repeat(np.arange(sim.N),d['count'])[keep]
    mol,origin=np.unique(z,return_inverse=True)
    np.testing.assert_array_equal(mol,sim.pt.inputs()[:306883])
    y=d['sign'][keep].astype('f')
    dose=d['deci'][keep].astype('f')
    sign=np.where(dose==-128,y,.6*y+.4*np.tanh(dose/10.))
    assert np.isin(y,[-1,1]).all()
    return Box(axis='h6',q=q,t=t,n=306883,i=origin.ravel(),c=lane[keep]//2637,target=target[keep],
               label=sign,y=y,slots=3,address=idx,anchors=anchors)
def kinase():
    doc,ref,frame,stereo,e,i=ex.axes()
    np.testing.assert_array_equal(ref,sim.pt.inputs()[306883+sim.Q:-sim.K]-sim.KIN)
    value=e['dose'].astype('f');sign=e['sign'].astype('f')
    for h in (0,1):
        ok=e['channel']==h
        value[ok]=(value[ok]-value[ok].mean())/value[ok].std().clip(.01)
    assert np.isfinite(value).all()and len(i)==114796
    return Box(axis='kinase',q=np.arange(ex.Q),t=np.arange(ex.T),n=len(ref),i=i.astype('i8'),
               c=e['channel'].astype('i8'),target=e['target'],label=np.tanh(value)+.38*sign,y=sign,slots=2)
def events(d):
    t=len(d.t);size=t*d.slots
    key=t*d.c+d.target
    width=d.i*d.slots+d.c
    count=np.bincount(width)
    center=np.bincount(width,weights=d.label)/np.maximum(count,1)
    n=count[width].astype('f')
    r=d.label-center[width]
    loc=[np.ones(len(n)),d.label,(d.y>0).astype('f'),(d.y<=0).astype('f'),r,np.sqrt(n/(n+2.))*r]
    matrices=[csr_matrix((a.astype('f'),(key,d.i)),shape=(size,d.n))for a in loc]
    stats=np.vstack([a.sum(1).A1 for a in matrices]).reshape(len(loc),d.slots,t)
    assert int(stats[0].sum())==len(n) and np.allclose(stats[0],stats[2]+stats[3])
    return vstack(matrices,format='csr'),stats
def fields(stats,raw,task):
    n,level,pos,neg,within,shrunk=raw
    count,old,cp,cw,mean,_=stats[...,None]
    shift=old/(count+1.)
    contrast=mean/(count+1.)
    ratio=(level-shift*n)/(n+6.)
    adjusted=(within-contrast*n)/(n+5.)
    absolute=level/(n+6.)
    positive=np.log1p(pos/12.)-np.log1p(cp/12.)
    weak=np.log1p(neg/12.)-np.log1p(cw/12.)
    distinct=positive-.55*weak
    coverage=np.log1p(n/24.)-np.log1p(count/24.)
    if task=='h6':
        def pair(x):
            return x[:2]+.30*x[1::-1]
        return dict(signed=pair(ratio),potency=pair(absolute),direct=pair(positive)+.46*positive[2],
            dose=pair(absolute+.68*adjusted),selective=pair(distinct)+.46*positive[2],
            paired=pair(adjusted),opportunity=pair(coverage)+.40*coverage[2],
            within=pair(shrunk/(n+3.)),balanced=pair(distinct+.55*ratio+.45*adjusted)+.42*positive[2])
    return dict(signed=ratio,potency=absolute,direct=positive,dose=absolute+.68*adjusted,
        selective=distinct,paired=adjusted,opportunity=coverage,within=shrunk/(n+3.),
        balanced=distinct+.55*ratio+.45*adjusted)
def bank(parent,axis,view):
    d=ROOT/parent
    q=d/(view+'.json');pin=sha(q);first=signed(q,pin)
    rec=signed(d/(view+'_'+axis+'.json'),first['banks'][axis])
    meta=rec['setup']
    assert meta==first['config'] and meta['worker']==sha(sim.__file__)and meta['descriptor']==sha(sim.SOURCE)
    assert meta['style'][0]==view and meta['plan']==sha(PLAN)and not meta['labels']and rec['axis']==axis
    f=SCR/parent/rec['stored'];assert sha(f)==rec['output']['sha']
    return np.load(f,allow_pickle=False,mmap_mode='r'),pin
def project(parent,d,view):
    x,receipt=bank(parent,d.axis,view)
    assert x.shape==(len(d.q),d.n)
    op,stats=events(d)
    def block(start):
        sl=slice(start,start+18)
        a=x[sl];assert np.isfinite(a).all()and a.min()>=0. and a.max()<=1.
        v=np.ascontiguousarray(a.T)
        ok=v.max(0)>0
        # Stable soft neighbourhood with equal total prior mass per query.
        r=np.square(v);r*=r
        weights=[]
        for power in (1,3,6):
            k=r**power
            k*=len(k)/np.maximum(k.sum(0,dtype='d'),1.e-28)
            weights.append(k)
        score=op@np.concatenate(weights,axis=1)
        raw=score.reshape(*stats.shape,3,v.shape[1])
        estimates={}
        for j,size in enumerate(('broad','middle','narrow')):
            for name,matrix in fields(stats,raw[:,:,:,j,:],d.axis).items():
                matrix=matrix.transpose(0,2,1)
                assert np.isfinite(matrix).all()
                matrix[:,~ok]=0.
                estimates[size+'_'+name]=matrix.astype('f')
        return estimates
    with ThreadPoolExecutor(max_workers=min(THREADS,14))as pool:
        batches=list(pool.map(block,range(0,len(x),18)))
    store={name:np.concatenate([b[name]for b in batches],axis=1)for name in batches[0]}
    assert all(v.shape==(2,len(x),len(d.t))and np.isfinite(v).all()for v in store.values())
    return store,receipt
def run(parent,tag,slot):
    start=time.monotonic()
    dest=ROOT/tag;dest.mkdir(exist_ok=True,parents=True)
    key=SLOTS[slot-1][0]
    for loader in [h6,kinase]:
        d=loader()
        target=dest/f'{key}_{d.axis}.json';path=SCR/tag/(target.stem+'.npz')
        if target.exists():
            v=signed(target,sha(target))
            assert v['code']==sha(__file__)and v['source']==parent and v['sha']==sha(path)
            continue
        store,pin=project(parent,d,key)
        h=save(path,**store,queries=d.q,targets=d.t)
        receipt=note(target,dict(code=sha(__file__),source=parent,parent=pin,plan=sha(PLAN),labels=False,
                     axis=d.axis,name=key,sha=h,proposals=list(store),job=os.environ['PBS_JOBID'],
                     source_records=len(d.i),seconds=round(time.monotonic()-start,3)))
        log('EMITTED',target.stem,receipt)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
