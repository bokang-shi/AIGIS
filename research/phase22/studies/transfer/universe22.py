"""Score every unfamiliar receptor before constructing any candidate list.

Factor the learned atom of a donor projection into a sparse receptor matrix
and a dense query matrix. Compare projected scores against the direct neural
forward pass on a probe before accepting any calendar year.
"""
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
from concurrent.futures import ThreadPoolExecutor
from risk22 import *
from gate22 import Model,MODEL,SEEDS,DESIGN,BUILDER,VIEWS
import torch
HERE=Path(__file__).resolve().parent
OUTS=['reported','active','observed_active','relative','preference']
BLOCK=128
DEPTH=128
def load_models(source,mode):
    f=ROOT/source/(mode+'.json')
    proof=json.loads(f.read_bytes())
    assert proof['builder']==BUILDER==sha(HERE/'risk22.py')
    assert proof['source']==DESIGN and proof['code']==sha(HERE/'gate22.py')
    assert proof['model']==mode and proof['epochs']>=12 and len(proof['stages'])==3
    models=[]
    for seed in SEEDS:
        d=MODEL/source/mode
        f1=d/(str(seed)+'.json')
        assert sha(f1)==proof['stages'][str(seed)]
        c=json.loads(f1.read_bytes())
        assert c['recipe']['model']==mode and c['recipe']['code']==proof['code']
        assert c['recipe']['seed']==seed and c['labels_through']==2019
        p=f1.with_suffix('.pt')
        assert sha(p)==c['weights']
        m=Model(mode)
        m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
        m.eval()
        models.append(m)
    return models,sha(f)

def project(z,models,swap):
    edge=edges(z)
    feat=traits(z,edge)
    x=molecule(z,swap)
    a=context(z)
    n,r=len(a),len(feat)
    d=len(z.source)
    terms=[]
    intercept=np.zeros((r,3),'f')
    ctx=[]
    # Controls use precisely the same omission, transforms and assertions.
    with torch.inference_mode():
        for m in models:
            base,w=m.receptor(torch.from_numpy(feat))
            intercept+=base.numpy()/len(models)
            weight=w.numpy()/len(models)
            gate=m.query(torch.from_numpy(a)).numpy()
            channels=np.asarray(VIEWS[m.mode],int)
            if not len(channels):continue
            shape=(r,len(channels)*10)
            id_=np.ascontiguousarray(z.index[:,channels]).reshape(shape).astype('i4')
            ptr=(np.arange(r+1,dtype='i4')*shape[1]).astype('i4')
            for h in range(3):
                for k in range(x.shape[2]):
                    wij=(edge[:,channels]*weight[:,h,:,k][:,channels,None]).reshape(shape)
                    # Merge duplicated donors across biological sources.
                    mat=csr_matrix((wij.reshape(-1),id_.reshape(-1).copy(),ptr.copy()),shape=(r,d))
                    mat.sum_duplicates();mat.eliminate_zeros();mat.sort_indices()
                    if mat.nnz:
                        terms.append((h,k,mat,gate[:,h,k].copy()))
                        intercept0=mat.shape
                        assert intercept0==(r,d)
    components=[np.ascontiguousarray(x[:,:,j].T)for j in range(x.shape[2])]
    with torch.inference_mode():
        rng=np.random.default_rng(384077)
        row=np.r_[0,25,100,127]
        cols=rng.integers(0,r,(len(row),279))
        ci=torch.from_numpy(cols.astype('i8'))
        dense=gather(z,edge,x,row,cols)
        expected=np.mean([m(torch.from_numpy(feat),torch.from_numpy(a[row]),ci,torch.from_numpy(dense)).numpy()
                          for m in models],axis=0)
    return NS(terms=terms,intercept=intercept,components=components,row=row,cols=cols,
              expected=expected,n=n,r=r)

def evaluate_chunk(z,i,batch=BLOCK):
    j=min(z.n,i+batch)
    out=np.empty((3,z.r,j-i),'f')
    out[:]=z.intercept.T[:,:,None]
    inputs=[np.ascontiguousarray(v[:,i:j])for v in z.components]
    for h,k,m,g in z.terms:
        prod=m@inputs[k]
        prod*=g[i:j][None,:]
        out[h]+=prod
    out=np.ascontiguousarray(out.transpose(0,2,1))
    assert np.isfinite(out).all()
    return out

def top(v):
    # Include exact ties at the boundary in receptor-axis order.
    q=np.argpartition(-v,DEPTH-1,axis=1)[:,:DEPTH]
    data=np.take_along_axis(v,q,axis=1)
    limit=data.min(1)
    unstable=(v>=limit[:,None]).sum(1)>DEPTH
    for row in np.flatnonzero(unstable):
        above=np.flatnonzero(v[row]>limit[row])
        same=np.flatnonzero(v[row]==limit[row])
        ids=np.r_[above,same[:(DEPTH-len(above))]]
        q[row]=ids
        data[row]=v[row,ids]
    order=np.lexsort((q,-data),axis=1)
    return np.take_along_axis(q,order,axis=1)

def packet(z,index):
    y=evaluate_chunk(z,index)
    report,active,sign=y
    s=report-np.logaddexp(0.,-sign)
    relative=active-z.intercept[None,:,1]
    logit=report*.33+active*.67-.58*np.logaddexp(0.,-sign)
    # Relative prediction is intentionally separate. Its objective favours
    # ligand specificity even for unpopular receptor classes.
    raw=[report,active,s,relative,logit]
    ids=np.stack([top(a)for a in raw],1)
    peaks=np.stack([logsumexp(a,axis=1)for a in raw],1)
    first=ids[:,:,:10].reshape(len(report),-1)
    table=np.stack([np.take_along_axis(a,first,1)for a in [report,active,sign]],2)
    return index,ids.astype('i2'),peaks,table.reshape(len(report),len(raw),10,3)

def infer(z,models,mode):
    t=time.monotonic()
    with threadpool_limits(limits=min(8,THREADS),user_api='blas'):
        t0=project(z,models,mode=='rewired')
    pilot=evaluate_chunk(t0,0)
    obtained=np.stack([piece[t0.row[:,None],t0.cols]for piece in pilot],2)
    err=np.abs(obtained-t0.expected)
    np.testing.assert_allclose(obtained,t0.expected,atol=2.e-5,rtol=1.e-5)
    log('CHECK',mode,len(t0.terms),len(z.row),len(z.risk),err.max(),round(time.monotonic()-t,2))
    m=len(OUTS)
    ids=np.empty((t0.n,m,DEPTH),'i2')
    norm=np.empty((t0.n,m),'f')
    peak=np.empty((t0.n,m,10,3),'f')
    # This allocation is shared by all release variants within one worker.
    with ThreadPoolExecutor(max_workers=THREADS)as pool:
        for i,j,q,b in pool.map(lambda ii:packet(t0,ii),range(0,t0.n,BLOCK)):
            ids[i:i+len(j)]=j;norm[i:i+len(j)]=q;peak[i:i+len(j)]=b
            if i%(BLOCK*36)==0:log('RANKED',mode,i,round(time.monotonic()-t,2))
    assert (np.diff(np.sort(ids,axis=2),axis=2)>0).all() and ids.min()>=0 and ids.max()<len(z.risk)
    assert np.isfinite(norm).all() and np.isfinite(peak).all()
    payload=dict(row=z.row,risks=z.risk,ids=z.risk[ids].astype('i2'),normalizer=norm,scores=peak,
                 intercept=t0.intercept,methods=np.array(OUTS),query=context(z))
    return payload,dict(max_error=float(err.max()),comparisons=err.size,seconds=round(time.monotonic()-t,2),
                        candidates=len(z.risk),queries=len(z.row))

def issue(source,tag,modes):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    mode=modes.split(',')[int(os.getenv('SLOT','1'))-1]
    models,pin=load_models(source,mode)
    base=ROOT/tag/mode
    cfg=dict(mode=mode,inputs=pin,source=source,methods=OUTS,program=sha(__file__),labels_through=2019,
             scoring='all_unfamiliar',seeds=SEEDS)
    ready={}
    for year in range(2020,2024):
        f=base/f'{year}.npz';path=f.with_suffix('.json')
        if path.exists():
            prior=json.loads(path.read_bytes())
            assert prior['settings']==cfg and sha(f)==prior['digest']
            ready[str(year)]=sha(path);continue
        z=original(year,-1)
        packet0,stats=infer(z,models,mode)
        digest=save(f,True,**packet0)
        ready[str(year)]=receipt(path,dict(settings=cfg,year=year,source=z.stamp,run=stats,digest=digest))
        log('ISSUED',year,mode,digest,stats)
        del packet0,z
    log('SEALED',mode,receipt(base/'issued.json',dict(settings=cfg,years=ready)))
if __name__=='__main__':issue(*sys.argv[1:])
