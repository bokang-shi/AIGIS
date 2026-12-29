"""Solve a chemical-query-specific historical kinase comparison graph."""
from types import SimpleNamespace as Box
from pathlib import Path
import sys,os,time
from concurrent.futures import ThreadPoolExecutor
import scipy.sparse as sp
from scipy.linalg import cho_factor,cho_solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import numpy as np
import examples22 as ex
from examples22 import Q,H,T,u,log,sha,save,note,THREADS
PLAN=Path(__file__).with_name('COMPETITION.md')
def panels(ev,ids):
    channel=ev['channel'].astype('i4');target=ev['target'].astype('i4')
    assert channel.min()==0 and channel.max()==1
    unit,inv,count=np.unique(ids*2+channel,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    A=sp.csr_matrix((np.ones(len(inv)),(inv,target)),shape=(len(unit),T))
    assert np.all(A.data==1.),int(A.data.max())
    n=count.astype('d')
    def centered(value):
        y=value.astype('d')
        out=np.zeros_like(y)
        for c in (0,1):
            i=channel==c
            out[i]=((y[i]-y[i].mean())/max(1.e-5,y[i].std())).clip(-4.,4.)
        return out
    data=np.column_stack([centered(ev[x])for x in ('value','sign','dose')])
    perm=np.lexsort((np.random.default_rng(50733).random(len(inv)),channel,target))
    sort=np.lexsort((channel,target))
    moved=np.empty_like(data);moved[sort]=data[perm]
    np.testing.assert_array_equal(target[perm],target[sort])
    np.testing.assert_array_equal(channel[perm],channel[sort])
    outcome=np.column_stack([data,moved@np.array([.35,.35,.3])])
    assert np.isfinite(outcome).all()
    intercept=np.array([np.bincount(inv,weights=col)/n for col in outcome.T]).T
    residual=outcome-intercept[inv]
    for r in residual.T:assert np.max(abs(np.bincount(inv,weights=r)))<1.e-7
    # A compound measured in one channel on one receptor contributes
    # to absolute evidence only. Use a separate comparison operator.
    subset=n>1
    assert subset.sum()>100
    activity=A[subset].tocsr()
    return Box(ids=unit//2,n=n,events=inv,target=target,response=outcome,center=residual,
                pair=subset,incidence=activity,selected=activity.T.tocsr())
def laplacian(r):
    z=u.graph(r,'plain')
    g={'unsmoothed':np.zeros_like(z,dtype='d')}
    for name in ('aligned','domain','pocket','control','rewired'):
        v=u.graph(r,name).astype('d')
        a=(v+v.T)/2.
        np.fill_diagonal(a,-np.inf)
        order=np.argsort(-a,axis=1,kind='stable')[:,:16]
        w=np.zeros_like(a);idx=np.arange(T)[:,None]
        w[idx,order]=softmax(14.*a[idx,order],axis=1)
        w=(w+w.T)/2
        g[name]=np.diag(w.sum(1))-w
    return g
def evaluate(i):
    out={}
    for key,sim,alpha in COVARIATES:
        d=sim[i,p.ids].astype('d')
        # Clip the nearest-neighbour fraction to avoid an exact analogue
        # letting a single within-ligand difference dominate every row.
        scale=max(.015,np.quantile(d,.9995))
        weight=np.exp((alpha*(d/scale-1.)).clip(-14,1.6))/(p.n**.42)
        k=weight[p.pair]
        a=p.selected@(p.incidence.multiply((k/p.n[p.pair])[:,None]))
        support=p.selected@k
        total=weight[p.events]
        anchor=np.bincount(p.target,weights=total,minlength=T)
        lap=np.diag(support)-a.toarray()
        assert np.max(abs(lap.sum(1)))<1.e-5
        def b(y):return np.column_stack([np.bincount(p.target,weights=total*v,minlength=T)for v in y.T])
        within=b(p.center)
        absolute=b(p.response)
        value=np.median(support[support>0])
        ridge=.35*value+1.e-5
        for name,g in GRAPHS.items():
            if key!='middle'and name not in ('aligned','unsmoothed'):continue
            for strength,label in ((0.,'paired'),(.17,'anchor')):
                matrix=lap+.45*value*g
                matrix.flat[::T+1]+=ridge+strength*anchor
                X=cho_solve(cho_factor(matrix,lower=True,check_finite=False),within+strength*absolute,check_finite=False)
                prefix=key+'_'+name+'_'+label
                out[prefix]=X[:,:3]@BLEND
                if key=='middle':
                    out[prefix+'_null']=X[:,3]
                    if name=='aligned':
                        for j,field in enumerate(('value','sign','dose')):out[prefix+'_'+field]=X[:,j]
        out[key+'_constant']=(absolute[:,:3]@BLEND)/(anchor+ridge)
        out[key+'_exposure']=np.log1p(anchor)
    return out
BLEND=np.asarray([.35,.35,.3])
def run(label):
    global p,COVARIATES,GRAPHS
    t=time.monotonic()
    root=u.OUTPUT/label;root.mkdir(parents=True,exist_ok=True)
    assert not (root/'issued.json').exists()
    doc,ref,frame,stereo,events,ids=ex.axes()
    p=panels(events,ids)
    with np.load(u.b.FILES/'surface.npz',allow_pickle=False)as z:
        region=Box(**{k:z[k]for k in u.REGION})
    GRAPHS=laplacian(region)
    log('PANEL',len(p.n),int(p.pair.sum()),int(p.n.max()),float(p.n.mean()),int(p.n[p.pair].sum()))
    raw=np.empty((len(ex.CHANNELS),Q,H),'f')
    ex.scores(doc,ref,raw)
    # Positive language similarities, stereochemistry-aware sparse views,
    # and locally rare structural features have different ranges.
    local=.24*raw[1]+.20*raw[2]+.18*raw[0]+.16*raw[3]+.12*raw[4]+.10*raw[5]
    rich=.60*local+.14*raw[6]+.12*raw[7]+.14*raw[8].clip(0.,1.)
    del raw
    COVARIATES=[('middle',rich,8.),('sharp',rich,16.),('chemical',local,8.)]
    new={}
    with threadpool_limits(1):
        with ThreadPoolExecutor(max_workers=min(THREADS,20))as pool:
            for i,res in enumerate(pool.map(evaluate,range(Q))):
                if i==0:new={k:np.zeros((Q,T),'f')for k in res}
                assert set(res)==set(new)
                for k,v in res.items():
                    assert np.isfinite(v).all()
                    new[k][i]=v
                if i%150==0:log('SOLVED',i,round(time.monotonic()-t,2))
    pin=save(root/'forecast.npz',**new)
    card=dict(code=sha(__file__),axis=ex.INDEX,helper=sha(ex.__file__),surface=u.SCREEN,
              plan=sha(PLAN),kinases=T,rows=Q,history=H,events=len(ids),panels=len(p.n),
              multi=int(p.pair.sum()),measurements=int(p.n[p.pair].sum()),receiving_labels=False,
              outputs=list(new),forecasts=pin,seconds=time.monotonic()-t)
    log('SEALED',note(root/'issued.json',card))
if __name__=='__main__':run(sys.argv[1])
