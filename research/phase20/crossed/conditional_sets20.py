"""Conditional distributions on measured activity sets in previously unseen panels."""
from base20 import *
import shape20 as shape
import gallery20 as gallery
from scipy.optimize import minimize
from scipy.special import expit
import itertools,multiprocessing as mp
from collections import defaultdict
TAG='bindingdb'
HERE=RUN/'conditioned_a'
WEIGHTS=Path(os.environ['XX'])/'models/crossed'/HERE.name
PIN={'repeat_profiles_a':'3a9ed0c7425b40f92296a59e5dccc992e91a576d07a205dc037ae1355c9deb96',
     'annotation_profiles_a':'394ec42689005f18e05785ed8a3313644a27347909ec707dbb93826a4fffd64f'}
CHEM=['drug_fp','drug_graph','drug_graph0','drug_graph2','drug_middle','drug_end']
DRAWS=[5231,91423,37913]
CODES=['CONDITIONING.md','conditional_sets20.py','base20.py','shape20.py','score20.py','gallery20.py']
def groups(v,y,rng,passes=5):
    # Condition on cardinality in a uniformly partitioned historical block.
    _,ids,n=np.unique(v,return_inverse=True,return_counts=True)
    ids=ids.ravel()
    roster=defaultdict(list)
    for turn in range(passes):
        a=rng.permutation(len(v));a=a[np.argsort(ids[a],kind='stable')]
        ind=np.r_[0,np.cumsum(n)]
        for j in np.flatnonzero(n>1):
            pos=a[ind[j]:ind[j+1]]
            for z in range(0,len(pos)-1,8):
                rows=pos[z:z+8];k=int(y[rows].sum())
                if 0<k<len(rows):
                    roster[len(rows),k].append(rows)
    design=[]
    for (width,k),parts in roster.items():
        grid=np.stack(parts)
        index=np.array(list(itertools.combinations(range(width),k)))
        mask=np.eye(width)[index].sum(1)
        assert (mask.sum(1)==k).all() and (mask<=1).all()
        assert np.all(y[grid].sum(1)==k)
        mass=(1+n[ids[grid[:,0]]]/24.)**-.5/passes
        design.append((grid,mask,mass))
    assert design
    return design
def partition_score(y,s,design):
    total=0.;gradient=np.zeros(len(s))
    for ix,mask,mass in design:
        b=s[ix];z=b@mask.T
        m=z.max(1)
        w=np.exp(z-m[:,None]);p=w.sum(1)
        total+=mass@(m+np.log(p)-(b*y[ix]).sum(1))
        residual=((w/p[:,None])@mask-y[ix])*mass[:,None]
        gradient+=np.bincount(ix.ravel(),weights=residual.ravel(),minlength=len(s))
    return total,gradient
def checks():
    gen=np.random.default_rng(18059)
    y=gen.integers(2,size=142).astype('d');z=gen.integers(10,size=len(y))
    s=gen.normal(size=len(z));d=groups(z,y,gen)
    loss,g=partition_score(y,s,d)
    h=gen.normal(size=len(y))
    left=partition_score(y,s-h*1.e-5,d)[0]
    right=partition_score(y,s+h*1.e-5,d)[0]
    assert abs(h@g-(right-left)/2.e-5)<1.e-7
    uu,vv=partition_score(y,s+gen.normal(size=10)[z],d)
    assert abs(uu-loss)<1.e-8 and np.max(abs(vv-g))<1.e-9
    for ix,mask,wt in d:
        assert np.all(z[ix]==z[ix[:,0],None])
        q=gen.permutation(ix.shape[1])
        assert np.allclose(np.exp(s[ix]@mask.T).sum(1),np.exp(s[ix[:,q]]@mask.T).sum(1))
    log('DERIVATIVE_AND_INVARIANCES',loss,abs(h@g-(right-left)/2.e-5))
def fit(x,y,model,reg):
    x=np.asarray(x,dtype='d',order='C')
    train=x[:len(y)];mu=train.mean(0);x=x-mu
    u=x[:len(y)]
    p0=np.log(y.mean()/(1.-y.mean()))
    def func(w):
        s=u@w
        if model is not None:
            f,g=partition_score(y,s,model)
        else:
            a=p0+s
            f=np.logaddexp(0,a).sum()-y@a
            g=expit(a)-y
        return f+.5*reg*(w@w),u.T@g+reg*w
    sol=minimize(func,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=165,ftol=2.e-10,gtol=2.e-5,maxcor=9))
    grad=float(np.abs(sol.jac).max())
    assert np.isfinite(sol.fun) and grad<.042,(grad,sol.message)
    v=x[len(y):]@sol.x
    assert np.isfinite(v).all()
    return v,np.r_[sol.x,mu],(int(sol.nit),float(sol.fun),grad)
def pairs(z,i,j,seed):
    rng=np.random.default_rng(seed)
    q=np.r_[i,j];drug=z['drug'];rec=z['t'];y=z['y'][i].astype('d')
    d=drug[q];t=rec[q];a=np.unique(drug[i]);b=np.unique(rec[i])
    centre=rng.choice(i,384,replace=False)
    mol=drug[centre];target=rec[centre]
    def profile(k):
        v=np.asarray(A[k][:,mol],dtype='f')
        sc=v[a].std(0)
        h=shape.normal((v-v[a].mean(0))/(sc+.2*np.mean(sc)+1.e-6))
        return shape.normal(h+4*np.maximum(h,0.)**2)
    matrix=[profile(k) for k in CHEM]
    fp=matrix[0];graph=shape.normal(sum(matrix[1:4]))
    lm=shape.normal(sum(matrix[4:6]))
    conformer=shape.normal(sum(shape.profile(shape.features(
                    shape.BANK.molecular[:,1:3,k].mean(1),a,shape.BANK.valid),mol)for k in [1,2,3]))
    parts=dict(fp=fp,graph=graph,language=lm,conformer=conformer)
    general=np.column_stack(list(parts.values()))*.5
    concentrated=shape.normal(np.maximum(general,0)**2)
    s=shape.BANK
    aligned=shape.normal(sum(shape.profile(shape.features(s.struct[:,1,k],b,s.available),target)for k in (1,2,3)))
    receptor=np.arange(len(aligned));receptor[b]=rng.permutation(b)
    chemistry=np.arange(len(general));chemistry[a]=rng.permutation(a)
    g=groups(rec[i],y,rng)
    cluster=groups(rec[i].astype('i8')*(int(z['dc'][i].max())+1)+z['dc'][i],y,rng)
    mix=groups(np.zeros(len(i),'i8'),y,rng)
    features=dict(total=general[d],reassigned=general[chemistry[d]],local=concentrated[d])
    features.update({name:a0[d]for name,a0 in parts.items()})
    for k,w in [('joint',aligned),('decoy',aligned[receptor])]:
        u=shape.normal(fp+graph+lm+conformer)
        features[k]=np.column_stack([general[d],.93*shape.normal(u[d]*w[t])])
    choices={k:(f,g,2.1)for k,f in features.items()}
    choices.update(classifier=(general[d],None,2.1),pooled=(general[d],mix,2.1),series=(general[d],cluster,2.1),
                   wider=(general[d],g,.48),stable=(general[d],g,7.))
    result={};params=dict(centre=centre,chemistry=chemistry,receptor=receptor)
    books={}
    for name,(data,design,reg)in choices.items():
        value,w,check=fit(data,y,design,reg)
        result[name]=value;params[name+'_fit']=w;books[name]=check
    for k in ['total','classifier','series','reassigned','pooled','local']:
        # Every target of the same compound in this cell receives the same scalar.
        v=result[k];idx=np.argsort(drug[j]);ident=drug[j][idx]
        assert np.max(abs(np.diff(v[idx]))*(ident[:-1]==ident[1:]))<1.e-7
    def blocks(p):
        return sum(len(ix)for ix,_,_ in p)
    return result,params,dict(conditions=[blocks(k)for k in (g,cluster,mix)],fits=books,seed=seed)
def worker(task):
    sd,c=task;z=DATA[sd][0]
    i,j=cut(z['fold'],c);disjoint(z,i,j);tick=time.monotonic()
    name=f'{sd}_{c:02d}';book=HERE/'ledger'/(name+'.json')
    p=HERE/'parts'/(name+'.npz');w=WEIGHTS/(name+'.npz')
    spec=dict(code=CODE,train=digest(i),holdout=digest(j),draws=DRAWS,axes=AX,prior=PIN)
    if book.exists():
        a=get(book);assert spec==a['spec']
        gallery.verified(p,a['out']);gallery.verified(w,a['weights'])
        return a
    res={};params={};entries=[]
    for h,seed in enumerate(DRAWS):
        v,k,m=pairs(z,i,j,seed+sd*3+c*997)
        entries.append(m)
        for key,t in v.items():res[f'{h}_{key}']=t
        for key,t in k.items():params[f'{h}_{key}']=t
    save(p,held=j,**res);save(w,**params)
    r=dict(key=name,out=sha(p),weights=sha(w),spec=spec,entries=entries,elapsed=time.monotonic()-tick)
    write(book,r);log('FITTED',name,len(res),round(r['elapsed'],2))
    return r
def describe(base,observed):
    v={k[2:]:np.mean([observed[f'{i}_{k[2:]}']for i in range(len(DRAWS))],axis=0)
       for k in observed if k.startswith('0_')}
    initial=base['no_t5'];x=v['total']
    r=base.copy()
    for name,correction in v.items():r['in_'+name]=initial+.35*correction
    for name in ['midpoint','wide','replicated','strict','independent']:
        r['add_'+name]=base[name]+.35*x
    for name,a in [('small',.15),('strong',.65),('full',1.)]:
        r[name]=initial+a*x
    r['change']=initial+.35*(x-v['classifier'])
    r['condition']=initial+.35*(x-v['pooled'])
    r['orientation']=initial+.35*(v['joint']-v['decoy'])
    r['mixed']=initial+.175*(x+v['joint'])
    for h in range(len(DRAWS)):r['draw_'+str(h)]=initial+.35*observed[f'{h}_total']
    return r
def aggregate(ledger):
    allrows={e['key']:e for e in ledger}
    assert len(allrows)==96
    results={}
    for sd,(z,base)in DATA.items():
        values={}
        for c in range(16):
            name=f'{sd}_{c:02d}';r=allrows[name];_,j=cut(z['fold'],c)
            a=array(gallery.verified(HERE/'parts'/(name+'.npz'),r['out']))
            np.testing.assert_array_equal(a.pop('held'),j)
            for k,v in a.items():
                q=values.setdefault(k,np.full(len(z['fold']),np.nan))
                assert np.isnan(q[j]).all()
                q[j]=v
        assert all(np.isfinite(q).all()for q in values.values())
        results[sd]=z,describe(base,values)
    sign_report(TAG,HERE,results,'in_total',CODE,ledger,
                ['no_t5','wide','replicated','strict','in_classifier','in_reassigned','in_total','in_decoy'])
    t={r['method']:r for r in csv.DictReader((HERE/'report'/TAG/'summary.tsv').open(),delimiter='\t')}
    assert abs(float(t['no_t5']['auroc'])-.710392)<1.e-6
    assert abs(float(t['no_t5']['within_drug'])-float(t['in_total']['within_drug']))<1.e-8
    log('PASSED')
def main():
    global CODE,DATA,A,AX
    checks();CODE={f:sha(ROOT/f)for f in CODES}
    shape.BANK,DATA=shape.load()
    A,AX=views(TAG,CHEM)
    for cohort,signature in PIN.items():
        q=RUN/cohort/'report'/TAG
        known=gallery.record(q/'verified.json',signature)
        x=array(gallery.verified(q/'forecasts.npz',known['files']['forecasts.npz']))
        for sd,(z,base)in DATA.items():
            np.testing.assert_array_equal(x['fold'+str(sd)],z['fold'])
            fields=dict(zip(x['names'].tolist(),x[str(sd)].T,strict=True))
            for k in {'no_t5','replicated','strict','independent'}&set(fields):
                base[k]=fields[k]
    tasks=list(itertools.product(SEEDS,range(16)))
    with ProcessPoolExecutor(max_workers=min(THREADS,24),mp_context=mp.get_context('fork'))as pool:
        ledger=list(pool.map(worker,tasks))
    aggregate(ledger)
if __name__=='__main__':
    with threadpool_limits(1):main()
