"""Cold–cold transfer through distributions restricted to historical observation support."""
from pathlib import Path
import sys,os,time,json,gc
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import base20 as b
b.SCR=Path(os.environ['XX_SCR'])/'crossed'
ROOT=Path(os.environ['XXII'])
AXES={'bindingdb':'38f8cc7deba28e89a042bb090648743e542a3c3819e5962a27050875d541da5a',
      'biosnap':'7ce137c843c5962ea461bed9c8617c8cf047dd5b6264b3b55dee3a7e8ea60c57'}
DSETS=[['drug_fp','drug_raw'],['drug_middle','drug_end','drug_graph'],['properties']]
PSETS=[['prot_local','pair_tr','pair_quad','pair_curvature'],['prot_esm','prot_pattern','prot_protbert'],
       ['bio_domain','bio_pathway','bio_molecular'],['bio_cavity','bio_whole','bio_region']]
NAMES=sum(DSETS+PSETS,[])
HERE=Path(__file__).parent

def scale(a,eps=1.e-5):
    return a/np.sqrt((a*a).sum(1,keepdims=True)).clip(eps)

def embeddings(views,groups,d,a,test,seed,shuffle=None):
    u,ia=np.unique(d[a],return_inverse=True);v,ib=np.unique(d[test],return_inverse=True)
    assert not np.intersect1d(u,v).size
    rng=np.random.default_rng(seed)
    loc=rng.choice(len(u),min(192,len(u)),replace=False)
    ids=np.r_[u,v]
    if shuffle is not None:ids=shuffle[ids]
    # Fit all centering, neighbourhood scales and landmarks only on train.
    allgroups=[]
    for keys in groups:
        gram=0.
        for key in keys:
            z=views[key]
            if key=='properties':
                x=z[ids].astype('f')
                x=((x-x[:len(u)].mean(0))/x[:len(u)].std(0).clip(1.e-4)).clip(-4.,4.)
            else:
                x=z[np.ix_(ids,ids[loc])].astype('f')
            active=(np.abs(x).sum(1)>1.e-8)
            x=x-(x[:len(u)]*active[:len(u),None]).sum(0)/max(1,int(active[:len(u)].sum()))
            x=scale(x*active[:,None])
            gram=gram+(x[len(u):]@x[:len(u)].T)/len(keys)
        q=(gram-gram.mean(1,keepdims=True))/gram.std(1,keepdims=True).clip(.03)
        allgroups.append(q.clip(-6.,8.))
    allgroups.append(sum(allgroups)/len(allgroups))
    return allgroups,ia.ravel(),ib.ravel()

def intercept(y,a,b0):
    controls=[a,b0]
    count=[np.bincount(row)for row in controls]
    mu=logit(np.clip(y.mean(),.015,.985))
    offsets=[np.zeros(len(x))for x in count]
    for it in range(14):
        for h,idx in enumerate(controls):
            pred=expit(mu+offsets[0][a]+offsets[1][b0])
            g=np.bincount(idx,y-pred)-.8*offsets[h]
            hess=np.bincount(idx,pred*(1.-pred))+.8
            offsets[h]+=.86*g/hess
        p=expit(mu+offsets[0][a]+offsets[1][b0])
        mu+=.8*(y-p).sum()/max(1.,(p*(1.-p)).sum())
    ad=offsets[0][a];ap=offsets[1][b0]
    fitted=expit(mu+ad+ap)
    residual=y-fitted
    return ad,ap,residual

def stats(z,i):
    y=z['y'][i].astype('f')
    d=z['drug'][i];p=z['t'][i]
    nd=np.bincount(d)[d].astype('f');nt=np.bincount(p)[p].astype('f')
    nc=np.bincount(z['dc'][i])[z['dc'][i]].astype('f')
    nf=np.bincount(z['tc'][i])[z['tc'][i]].astype('f')
    a,t,e=intercept(y,d,p)
    def stack(*args):return np.ascontiguousarray(np.stack(args,axis=1),'f')
    molecular=stack(y,np.log(nd),np.log(nc),y/nd,nd==1)
    allpairs=stack(y,a,t,e,np.log(nd),np.log(nt),np.log(nc),np.log(nf),nd==1,nt==1,
        y/nd,y/nt,1./nd,1./nt,1./np.sqrt(nd*nt),y*e)
    balanced=(nd*nt)**(-.54)
    return molecular,allpairs,balanced,1./nd,1./nt

def field(z,views,i,j,seed,perm):
    b.disjoint(z,i,j)
    x,ax,bx=embeddings(views,DSETS,z['drug'],i,j,seed)
    y,ay,by=embeddings(views,PSETS,z['t'],i,j,seed+9)
    r,ar,br=embeddings(views,PSETS,z['t'],i,j,seed+9,perm)
    assert np.array_equal(ay,ar) and np.array_equal(by,br)
    molecular,both,balanced,ad,at=stats(z,i)
    # Neighbourhood log densities scale with the training support size.
    out={}
    def collect(label,item):
        mat=np.ascontiguousarray(item,dtype='f')
        assert np.isfinite(mat).all() and len(mat)==len(j)
        out.setdefault(label,[]).append(mat)
    def summarize(g,a,v,w,values):
        kernel=(np.exp(g)*1.)[:,a]*w
        mass=kernel.sum(1,keepdims=True).clip(1.e-9)
        h=kernel/mass
        dens=np.c_[np.log(mass/len(a)),np.max(h,axis=1),(h*h).sum(1),h@values]
        return dens[v]
    for k,g in enumerate(x):
        for inv in (1.,3.):
            collect('molecule',summarize(inv*g,ax,bx,ad,molecular))
            collect('by_drug',summarize(inv*g,ax,bx,ad,both))
    for roots,label in [(y,'real'),(r,'null')]:
        for k,g in enumerate(roots):
            for inv in (1.,3.):collect('target_'+label,summarize(inv*g,ay,by,at,both))
        # Joint likelihoods over observed edges. Mixing both row and column
        # densities is symmetric. Cross-terms can only use confirmed rows.
        pairs=[(-1,-1,1.2),(-1,-1,2.7),(0,0,1.8),(1,1,1.8),(0,2,1.8),(1,3,1.8),(2,-1,1.2)]
        for left,right,temp in pairs:
            u=x[left];v=roots[right]
            blocks=[]
            for start in range(0,len(j),126):
                h=slice(start,start+126)
                dx=u[bx[h]][:,ax]
                dy=v[by[h]][:,ay]
                values=np.exp(temp*(dx+dy-8.))*balanced
                mass=values.sum(1,keepdims=True).clip(1.e-25)
                values/=mass
                est=values@both
                a=(values*dx).sum(1);b0=(values*dy).sum(1)
                co=(values*(dx-a[:,None])*(dy-b0[:,None])).sum(1)
                dmax=(values*dx*(both[:,0]-est[:,:1])).sum(1)
                tmax=(values*dy*(both[:,0]-est[:,:1])).sum(1)
                blocks.append(np.c_[np.log(mass/len(i)),values.max(1),(values*values).sum(1),
                              a,b0,co,dmax,tmax,est])
            collect('pair_'+label,np.vstack(blocks))
    return {k:np.ascontiguousarray(np.hstack(v),'f') for k,v in out.items()}

def nested(tag,outdir,sd,cell,views,stamp,seed,versions):
    start=time.monotonic()
    f=outdir/f'{sd}_{cell:02d}'
    marker=f.with_suffix('.json')
    output=f.with_suffix('.npz')
    z=b.pack(tag,sd)
    i,j=b.cut(z['fold'],cell);b.disjoint(z,i,j)
    spec=dict(seed=sd,cell=cell,training=b.digest(i),held=b.digest(j),axes=stamp,
              label=b.digest(z['y'][i]),code=versions,draw=seed)
    if marker.is_file():
        q=b.get(marker)
        assert q['cfg']==spec and b.sha(output)==q['data'] and all(b.sha(f/k)==v for k,v in q['models'].items())
        return
    shuffle=np.random.default_rng(seed+491).permutation(len(views['prot_local']))
    context={};count=np.zeros(len(i),'i4')
    for second in np.unique(z['fold'][i]):
        keep,take=b.cut(z['fold'][i],int(second))
        train=i[keep];valid=i[take]
        assert not np.intersect1d(train,valid).size and len(valid)>0
        b.disjoint(z,train,j)
        field0=field(z,views,train,valid,seed+int(second)*293,shuffle)
        for name,a in field0.items():
            if name not in context:context[name]=np.zeros((len(i),a.shape[1]),'f')
            context[name][take]=a
        count[take]+=1
    assert np.all(count==1)
    validation=field(z,views,i,j,seed+20012,shuffle)
    b.log('NESTED',tag,sd,cell,round(time.monotonic()-start,1),len(i),len(j))
    root=Path(os.environ['SCR'])/'density22'/outdir.parent.name/tag
    root.mkdir(exist_ok=True,parents=True)
    b.save(root/output.name,**context,**{'held_'+k:v for k,v in validation.items()},i=i,j=j)
    y=z['y'][i].astype('i4')
    models={};order={};params={};results={}
    f.mkdir(exist_ok=True,parents=True)
    for arm,inputs in [
        ('molecule',['molecule']),
        ('margins',['molecule','by_drug','target_real']),
        ('aligned',['molecule','by_drug','target_real','pair_real']),
        ('reassigned',['molecule','by_drug','target_null','pair_null']),
        ('joint_only',['pair_real']),
    ]:
        X=np.hstack([context[v]for v in inputs])
        T=np.hstack([validation[v]for v in inputs])
        order[arm]=inputs
        scale0=StandardScaler().fit(X)
        if arm in ('aligned','reassigned','molecule'):
            simple=LogisticRegression(C=.009,solver='lbfgs',max_iter=440,tol=.0002)
            simple.fit(scale0.transform(X).clip(-6,6),y)
            results[arm+'_linear']=simple.decision_function(scale0.transform(T).clip(-6,6))
            dest=f/(arm+'_linear.npz')
            b.save(dest,mean=scale0.mean_,std=scale0.scale_,coef=simple.coef_,intercept=simple.intercept_)
            models[dest.name]=b.sha(dest)
        for k,(depth,steps,leaves,minimum)in enumerate([(3,100,7,65),(6,155,25,45)]):
            if k==1 and arm in ('margins','joint_only'):continue
            cfg=dict(objective='binary',metric='None',num_threads=b.THREADS,force_col_wise=True,verbosity=-1,
                     seed=seed+k,deterministic=True,learning_rate=.041,max_bin=99,max_depth=depth,
                     num_leaves=leaves,min_data_in_leaf=minimum,feature_fraction=.54,bagging_fraction=.88,
                     bagging_freq=2,lambda_l2=4.,max_delta_step=1.)
            name=arm+'_'+('local'if k else 'shallow')
            params[name]=dict(steps=steps,settings=cfg)
            md=lgb.train(cfg,lgb.Dataset(X,label=y),num_boost_round=steps)
            results[name]=md.predict(T,num_threads=b.THREADS,raw_score=True)
            file=f/(name+'.txt');md.save_model(str(file));models[file.name]=b.sha(file)
    assert all(len(v)==len(j)and np.isfinite(v).all()for v in results.values())
    b.save(output,i=i,j=j,**results)
    seconds=round(time.monotonic()-start,2)
    b.write(marker,dict(cfg=spec,data=b.sha(output),columns=order,params=params,models=models,
            seconds=seconds,job=os.environ['PBS_JOBID'],release=os.environ['REL'],held_outcomes=False,
            cache=b.sha(root/output.name)))
    b.log('DONE',tag,sd,cell,seconds)

def run(tag,series,start,stride):
    views,stamp=b.views(tag,NAMES)
    assert AXES[tag]==stamp
    outdir=ROOT/'models/crossed'/series/tag
    outdir.mkdir(parents=True,exist_ok=True)
    versions={name:b.sha(HERE/name) for name in ['density22.py','DENSITY.md','base20.py','reference19.py','manifest.json']}
    with threadpool_limits(1,user_api='blas'):
        for idx in range(start,96,stride):
            sd=b.SEEDS[idx//16];cell=idx%16
            nested(tag,outdir,sd,cell,views,stamp,sd*7+cell,versions)
            gc.collect()
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(os.environ['SLOT'])-1,int(sys.argv[3]))
