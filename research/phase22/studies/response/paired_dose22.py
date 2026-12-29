"""Transfer relative selectivity from two concentrations on the historical D roster.

The outcome-free query features and the 135-compound training matrix are the
only molecular inputs. Internal folds preserve chemistry groups. No labels or
eligibility masks from receiving molecules are available to this learner.
"""
from pathlib import Path
import numpy as np
import os,sys,time,hashlib,json,csv
import scipy.linalg as la
from scipy.stats import rankdata
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from threadpoolctl import threadpool_limits

ROOT=Path(os.environ['XXII'])
BLOCK=ROOT/'inputs/response/percent'
CARD='8abf5a723dc7cf2c36edda921b18f847b321affd4fbaeb31b5678eafa446ba8d'
SEED=290722
START=time.time()
def say(*items):print(round(time.time()-START,2),*items,flush=True)
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,sort_keys=True,indent=1,allow_nan=False)+'\n')
    tmp.replace(p)
def table(p,data):
    with p.open('w',encoding='utf8',newline='')as f:
        t=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t',lineterminator='\n')
        t.writeheader()
        t.writerows(data)
def data():
    if 'PBS_JOBID' in os.environ:
        proof=ROOT/'receipts/prDose22A-74afc4f4cfe7ead1.json'
        assert sha(proof)=='74afc4f4cfe7ead1248e4e2b8d17ea4e98571df6138345eaed03def7f2d7953b'
        for k,v in json.loads(proof.read_bytes()).items():
            assert (ROOT/k).stat().st_size==v['bytes']and sha(ROOT/k)==v['sha256']
        say('VERIFIED',4,sha(proof))
    meta=BLOCK/'blocks.json'
    assert sha(meta)==CARD
    m=json.loads(meta.read_bytes())
    assert m['measured_pairs']==29019 and not m['outcomes'] and sha(BLOCK/'blocks.npz')==m['digest']
    with np.load(BLOCK/'blocks.npz',allow_pickle=False)as f:return {k:f[k]for k in f.files}

def z(x,axis=1):
    return (x-x.mean(axis,keepdims=True))/x.std(axis,keepdims=True).clip(1.e-5)
def centred(x):
    return x-x.mean(1,keepdims=True)-x.mean(0,keepdims=True)+x.mean()
def cosine(x):
    x=x/np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-8)
    return x@x.T

def labels(d):
    p=d['mean'].copy()
    count=d['count']
    valid=count>0
    # Fill six missing concentrations only from the other measured dose on the same pair.
    # No column or fold information enters the transformation.
    assert valid.any(2).all()
    one=p[:,:,0];ten=p[:,:,1]
    one[~valid[:,:,0]]=ten[~valid[:,:,0]]
    ten[~valid[:,:,1]]=one[~valid[:,:,1]]
    p=np.clip(p*.01,.008,.992)
    potency=np.log10(p/(1.-p))+np.array([.5,-.5])
    certainty=(p*(1.-p))**.6
    lo,hi=p.transpose(2,0,1)
    def rank(u):return rankdata(u,axis=1)/u.shape[1]
    return dict(response=.55*lo+.45*hi,first=lo,second=hi,quantile=.5*(rank(lo)+rank(hi)),
                inferred=(potency*certainty).sum(2)/certainty.sum(2),
                discordance=hi-lo,threshold=((lo>.65).astype(float)-(hi<=.25).astype(float)))
def kernels(d):
    mol=d['mol'];x=np.concatenate((d['x'][mol],d['query']),axis=0)
    bits=np.unpackbits(x,axis=2).astype('f')
    kernels=[]
    for i in range(5):
        y=bits[:,i];u=(y@y.T).astype('d')
        den=np.diag(u)
        kernels.append(u/(den[:,None]+den-u).clip(1.))
    m=np.mean(kernels,axis=0)
    assert np.allclose(np.diag(m),1.,atol=.0001)
    return m,kernels,bits.reshape(len(x),-1)

def routes(k,views,raw,train,test,ys,seed,threads,trees):
    def pick(x):return x[np.ix_(test,train)]
    Y={u:y[train]for u,y in ys.items()}
    def weights(u):return u/u.sum(1,keepdims=True).clip(1.e-9)
    for name,w in [('near',weights(pick(k)**7)),('top',weights(np.exp(28.*pick(k)))),
            ('peak',weights(np.exp(42.*pick(k)))),('uniform',weights(1.+0.*pick(k)))]:
        for key in ('response','inferred','quantile'):
            yield name+'_'+key,w@Y[key]
    for method,K,noise in [('sim',k,.08),('close',k**2,.13),('wide',k,.8),('contrast',.3*k+.7*k**4,.12),
                            ('local',np.exp(-6+6*k),.14)]+[('view'+str(i),v,.18)for i,v in enumerate(views)]:
        K0=K[np.ix_(train,train)].copy()
        K1=pick(K).copy()
        h=K0.mean(0)
        K1-=h[None,:];K1-=K1.mean(1,keepdims=True)
        K0=centred(K0)
        w=la.solve(K0+noise*np.eye(len(train)),K1.T,assume_a='pos').T
        for n,y in Y.items():
            if method!='sim' and n not in ('inferred','response'):continue
            yield method+'_'+n,w@y+y.mean(0)
    if trees:
        for tag,n_estimators,features,kind,name,unit in [
            ('extra',512,.012,ExtraTreesRegressor,'response',False),
            ('interaction',512,.025,ExtraTreesRegressor,'inferred',True),
            ('forest',512,.05,RandomForestRegressor,'response',True),
            ('inhibition',384,.10,ExtraTreesRegressor,'threshold',False)]:
            y=Y[name];x=raw
            if unit:y=z(y)
            if tag=='inhibition':
                x=np.column_stack([v[:,train]for v in views]).astype('f')
            fit=kind(n_estimators=n_estimators,max_features=features,random_state=seed,n_jobs=threads)
            fit.fit(x[train],y)
            yield tag,fit.predict(x[test])
def evaluate(pred,y):
    positive=(y['first']>.65)
    weak=(y['second']<=.25)
    mixed=positive.any(1)&weak.any(1)
    def auc(x,p,n):
        index=(p|n);valid=(p.sum(1)>0)&(n.sum(1)>0)
        ranks=rankdata(np.where(index,x,np.inf),axis=1)
        r=(ranks*p).sum(1);h=p.sum(1);l=n.sum(1)
        return float(((r-h*(h+1)/2)[valid]/(h*l)[valid]).mean())
    focus=(positive&~weak);other=weak&~positive
    s=centred(y['response']);t=centred(pred)
    corr=(s*t).mean()/(s.std()*max(t.std(),1.e-8))
    return dict(query=auc(pred,focus,other),protein=auc(pred.T,focus.T,other.T),interaction=float(corr),
                rho=float((z(rankdata(pred,axis=1))*z(rankdata(y['response'],axis=1))).mean()),
                low_count=int(focus.sum()),high_count=int(other.sum()),valid=int((focus.any(1)&other.any(1)).sum()))
def ensemble(fits,seen,y):
    keys=[k for k in fits if not k.startswith(('uniform','sim_discordance'))]
    methods={};weights={}
    for key,target in [('raw',y['response']),('dose',y['inferred']),('order',y['quantile'])]:
        for version,pre in [('select',centred),('receptor',lambda x:x-x.mean(0,keepdims=True))]:
            name=version+'_'+key
            A=np.column_stack([pre(seen[k]).ravel()for k in keys])
            val=pre(target).ravel()
            scale=A.std(0).clip(1.e-5)
            u=A/scale;lam=len(u)*.06
            coefs=nnls(np.vstack([u,np.eye(len(keys))*np.sqrt(lam)]),
                np.r_[val/val.std(),np.zeros(len(keys))],maxiter=500)[0]
            assert np.isfinite(coefs).all() and coefs.sum()>0
            # Fit the selector internally only. Never use 573-query population means.
            methods[name]=sum(w*pred for w,pred in zip(coefs/scale,[fits[k]for k in keys]))
            weights[name]={k:float(w)for k,w in zip(keys,coefs/scale)if w>1.e-8}
    return methods,weights

def run(label,trees=True):
    dst=ROOT/'results/response'/label
    dst.mkdir(exist_ok=True,parents=True)
    assert not (dst/'ready.json').is_file()
    d=data();y=labels(d);k,v,x=kernels(d)
    mol=d['mol'];n=len(mol)
    assert x.shape==(708,10240)and n==135
    groups=d['groups'][mol]
    unique,ix=np.unique(groups,return_inverse=True)
    assert len(unique)==114
    folds=(np.random.default_rng(SEED).permutation(len(unique))%8)[ix.ravel()]
    assert len(np.unique(folds))==8
    seen={};fits={};splits=[];threads=int(os.environ.get('THREADS','2'))
    for f in range(9):
        train=np.flatnonzero(folds!=f)
        test=np.flatnonzero(folds==f)if f<8 else np.arange(n,len(x))
        if f<8:assert not np.intersect1d(groups[train],groups[test]).size
        splits.append(dict(fold=f,train=len(train),test=len(test)))
        for key,pred in routes(k,v,x,train,test,y,SEED+f,threads,trees):
            assert np.isfinite(pred).all()
            if f<8:seen.setdefault(key,np.full_like(y['response'],np.nan))[test]=pred
            else:fits[key]=pred
        say('FOLD',splits[-1],len(seen),len(fits))
    assert set(seen)==set(fits)and all(np.isfinite(x).all()for x in seen.values())
    stats=[dict(route=key,**evaluate(x,y))for key,x in seen.items()]
    more,weights=ensemble(fits,seen,y)
    fits.update(more)
    w=k[n:,:n]
    meta=dict(maximum=w.max(1),peak=np.argsort(-w,axis=1,kind='stable')[:,:6])
    # The reassignment is made on the source rows, so the prediction formula remains identical.
    p=np.random.default_rng(SEED+359).permutation(n)
    for key,pred in routes(k,v,x,np.arange(n),np.arange(n,len(x)),{a:b[p]for a,b in y.items()},SEED,threads,False):
        if key in ('sim_response','sim_inferred','top_inferred','near_response'):fits['scrambled_'+key]=pred
    packet=dst/'transfer.npz'
    np.savez_compressed(packet,**{k:u.astype('f')for k,u in fits.items()},**meta,targets=d['targets'])
    table(dst/'internal.tsv',stats)
    write(dst/'coefficients.json',weights)
    write(dst/'ready.json',dict(source=sha(Path(__file__)),inputs=CARD,packet=sha(packet),splits=splits,
        seed=SEED,trees=trees,internal=sha(dst/'internal.tsv'),weights=sha(dst/'coefficients.json'),predictions=sorted(fits),
        output_shape=[573,215],chemistry_groups=114,diagnostic_labels=False))
    say('ISSUED',len(fits),sha(dst/'ready.json'),packet.stat().st_size)
if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        run(sys.argv[1],len(sys.argv)==2)
