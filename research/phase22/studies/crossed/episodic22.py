"""Differentiable transfer across nested double exclusions. CPU, restart per rectangle."""
from pathlib import Path
import os,sys,time,multiprocessing as mp
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit,softmax
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
from readthrough22 import ROOT,b,unpack
b.SCR=Path(os.environ['XX_SCR'])/'crossed'
PLAN=Path(__file__).with_name('GATES.md')
AXES={'bindingdb':'38f8cc7deba28e89a042bb090648743e542a3c3819e5962a27050875d541da5a',
      'biosnap':'7ce137c843c5962ea461bed9c8617c8cf047dd5b6264b3b55dee3a7e8ea60c57'}
DRUG=['drug_fp','drug_raw','drug_middle','drug_graph','drug_end','properties']
PROT=['prot_local','pair_tr','pair_quad','prot_esm','prot_protbert','prot_pattern',
      'bio_domain','bio_molecular','bio_pathway','bio_cavity','bio_region','bio_whole']
MODES=('internal','signed','permuted')
LOSSES=('population','within')
HYPER=['drug','protein','dyad','sharp','same_drug','same_protein','diagonal']
BASE=np.log(np.asarray([.32,.32,.32,.18,.18,.18,1.12]))
def units(q,a):
    x=q.astype('f')
    ok=(np.abs(x).sum(1)>1.e-7)[:,None]
    ref=x[a]
    x-=ref.sum(0)/max(1.,float(ok[a].sum()))
    x*=ok
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-6)
def gram(data,aux,mode,names,side,axis,n,rng):
    ids,ix=np.unique(axis,return_inverse=True)
    ix=ix.ravel()
    fit=np.unique(ix[:n])
    anchors=ids[rng.choice(fit,min(224,len(fit)),replace=False)]
    def project(k):
        if k=='properties':
            x=data[k][ids].astype('f')
            x=np.clip((x-x[fit].mean(0))/np.maximum(x[fit].std(0),.00001),-4.,4.)
        elif k.startswith('other_'):
            label=side+'_'+k.split('_',1)[1]
            x=.70*aux[label][ids]+.30*aux[label+'_other'][ids]
        else:x=data[k][np.ix_(ids,anchors)]
        h=units(x,fit)
        return h@h.T
    keys=names+([]if mode=='internal'else['other_'+mode,'other_presence'])
    # A single layout for the two auxiliary controls. Every feature vector
    # has been centred on the outer training entities only.
    cube=np.empty((len(keys),len(ids),len(ids)),np.float32)
    for m,k in enumerate(keys):cube[m]=project(k)
    assert np.isfinite(cube).all()
    return cube,ix,anchors,keys
def pairs(positive,drug,target):
    a=np.flatnonzero(positive>0);w=np.flatnonzero(positive<0)
    ix=np.repeat(a,len(w));iy=np.tile(w,len(a))
    assert len(ix)>0
    return ix,iy,(drug[ix]==drug[iy]),(target[ix]==target[iy])
def objective(pred,duel,loss):
    a,z,d,t=duel
    coeff=(.62,.21,.17)if loss=='population'else(.10,.47,.43)
    weight=coeff[0]/len(a)+coeff[1]*d/max(1,d.sum())+coeff[2]*t/max(1,t.sum())
    weight/=weight.sum()
    diff=2.*(pred[a]-pred[z])
    grad=-2.*weight*expit(-diff)
    return float(weight@np.logaddexp(-diff,0.)),(np.bincount(a,weights=grad,minlength=len(pred))-
                                            np.bincount(z,weights=grad,minlength=len(pred)))
def parameters(z,nd,nt):
    return softmax(z[:nd]),softmax(z[nd:nd+nt]),np.exp(z[nd+nt:])
def episode(z,inputs,y,duel,loss):
    xd,xt,sd,st=inputs
    nd,nt=len(xd),len(xt)
    wd,wt,u=parameters(z,nd,nt)
    # Dual basis kernels E[phi_D phi_D'] and E[phi_T phi_T'].
    d=(wd.astype(xd.dtype)@xd.reshape(nd,-1)).reshape(sd.shape)
    t=(wt.astype(xt.dtype)@xt.reshape(nt,-1)).reshape(st.shape)
    a,c,f,h,p,q,r=u.astype(d.dtype)
    n=len(y)
    v=d*t
    K=a*d+c*t+v*(f+h*v)+p*sd+q*st
    K[:n].flat[::n+1]+=r
    factor=cho_factor(K[:n],lower=True,check_finite=False)
    sol=cho_solve(factor,y,check_finite=False)
    pred=K[n:]@sol
    score,gradient=objective(pred,duel,loss)
    grad=gradient.astype(d.dtype)
    # Implicit gradient dK_qa alpha - K_qa K_aa^{-1} dK_aa alpha.
    weight=np.r_[-cho_solve(factor,K[n:].T@grad,check_finite=False),grad]
    g=weight[:,None]*sol[None,:]
    dg=(a+t*(f+2*h*v))*g
    tg=(c+d*(f+2*h*v))*g
    dl=xd.reshape(nd,-1)@dg.ravel()
    tl=xt.reshape(nt,-1)@tg.ravel()
    hd=np.array([(g*d).sum(),(g*t).sum(),(g*v).sum(),(g*v*v).sum(),
                (g*sd).sum(),(g*st).sum(),np.trace(g[:n])])*u
    return score,np.r_[wd*(dl-wd@dl),wt*(tl-wt@tl),hd]
def samples(ds,ts,dc,tc,sign,generator,steps):
    # Subsample entire clusters before choosing rows for each disjoint role.
    id_d,du=np.unique(dc,return_inverse=True);id_t,tu=np.unique(tc,return_inverse=True)
    du=du.ravel();tu=tu.ravel()
    accepted=0
    for _ in range(steps*12):
        d=(generator.random(len(id_d))<.32)[du]
        t=(generator.random(len(id_t))<.32)[tu]
        left=np.flatnonzero(~d&~t);right=np.flatnonzero(d&t)
        if len(left)<192 or len(right)<70:continue
        if len(left)>384:left=generator.choice(left,384,replace=False)
        if len(right)>232:
            # Restrict to panels from one axis to retain mixed queries.
            group=ds[right]if accepted%2 else ts[right]
            unique,inv=np.unique(group,return_inverse=True)
            ranks=generator.permutation(len(unique))[inv.ravel()]
            right=right[np.argsort(ranks+generator.random(len(ranks)),kind='stable')[:232]]
        if min(np.count_nonzero(sign[right]>0),np.count_nonzero(sign[right]<0))<4:continue
        assert not np.intersect1d(dc[left],dc[right]).size and not np.intersect1d(tc[left],tc[right]).size
        train=sign[left].astype('f')
        yield np.r_[left,right],train-train.mean(),pairs(sign[right],ds[right],ts[right])
        accepted+=1
        if accepted==steps:return
    raise ValueError('Not enough inner rectangles')
def tensors(cube,ix,draw,n):
    u=ix[draw];v=u[:n]
    return cube[:,u[:,None],v[None,:]],u[:,None]==v[None,:]
def train(draws,drug,target):
    nd=len(drug[0]);nt=len(target[0])
    start=np.r_[np.zeros(nd+nt),BASE]
    pop={k:[start.copy(),np.zeros_like(start),np.zeros_like(start),[],[]]for k in LOSSES}
    for step,(ids,y,duel)in enumerate(draws,1):
        xd,sd=tensors(*drug,ids,len(y))
        xt,st=tensors(*target,ids,len(y))
        mats=xd,xt,sd,st
        for method,(z,mu,var,losses,history)in pop.items():
            err,dz=episode(z,mats,y,duel,method)
            assert np.isfinite(dz).all()and np.isfinite(err)
            losses.append(err)
            grad=dz+.00035*(z-start)
            mu[:]=.88*mu+.12*grad
            var[:]=.975*var+.025*grad**2
            z-=.109*mu/(1-.88**step)/(np.sqrt(var/(1-.975**step))+.000015)
            z[:]=np.clip(z,start-3.45,start+3.45)
            history.append(z.copy())
    return dict(fixed=start,**{k:np.mean(h[-max(4,len(h)//2):],axis=0)for k,(_,_,_,_,h)in pop.items()}),{
        k:np.asarray(v[3])for k,v in pop.items()}
def deploy(z,drug,target,y):
    gd,d=drug;gt,t=target
    dw,tw,u=parameters(z,len(gd),len(gt))
    a,c,f,h,p,q,r=u.astype('f')
    L=(dw.astype('f')@gd.reshape(len(dw),-1)).reshape(gd.shape[1:])
    R=(tw.astype('f')@gt.reshape(len(tw),-1)).reshape(gt.shape[1:])
    n=len(y)
    # Build in row bands to keep peak resident memory bounded.
    big=np.empty((n,n),dtype='f',order='F')
    def kernel(v):
        x=L[np.ix_(d[v],d[:n])];w=R[np.ix_(t[v],t[:n])]
        m=x*w
        return a*x,c*w,m*(f+h*m)
    for start in range(0,n,256):
        band=slice(start,min(n,start+256))
        x,w,m=kernel(band)
        big[band,:]=x+w+m+p*(d[band,None]==d[None,:n])+q*(t[band,None]==t[None,:n])
    big.flat[::n+1]+=r
    factor=cho_factor(big,lower=True,overwrite_a=True,check_finite=False)
    beta=cho_solve(factor,y-y.mean(),check_finite=False)
    parts=[]
    for start in range(n,len(d),256):
        parts.append(np.column_stack([block@beta for block in kernel(slice(start,start+256))]))
    out=np.vstack(parts)
    assert out.shape==(len(d)-n,3)and np.isfinite(out).all()
    return out,beta
def key_cfg(sd,cell,mode,i,j,y,seed,steps,worker,axis,aux):
    return dict(sd=sd,cell=cell,mode=mode,fit=b.digest(i),challenge=b.digest(j),responses=b.digest(y),
        steps=steps,seed=seed,version=worker,axis=axis,extra=aux if mode!='internal'else None,design=b.sha(PLAN))
def fit(task):
    sd,cell,mode,repeat,steps=task
    begin=time.monotonic()
    z=DATA[sd];i,j=b.cut(z['fold'],cell);b.disjoint(z,i,j)
    y=(2*z['y'][i].astype('f')-1)
    seed=sd*1037+repeat*87941+cell*239
    cfg=key_cfg(sd,cell,mode,i,j,y,seed,steps,CODE,PIN,AUXPIN)
    root=DEST/f'{sd}_{cell:02}_{mode}_{repeat}'
    packet=root.with_suffix('.npz');receipt=root.with_suffix('.json')
    if receipt.exists():
        doc=b.get(receipt);assert doc['spec']==cfg and b.sha(packet)==doc['packet']
        return 0.
    rng=np.random.default_rng(seed)
    sel=np.r_[i,j];n=len(i)
    drug,d,da,namesd=gram(VIEWS,AUX,mode,DRUG,'d',z['drug'][sel],n,rng)
    prot,t,ta,namest=gram(VIEWS,AUX,mode,PROT,'t',z['t'][sel],n,rng)
    stream=samples(d[:n],t[:n],z['dc'][i],z['tc'][i],y,rng,steps)
    weights,paths=train(stream,(drug,d),(prot,t))
    pkg=dict(i=i,j=j,drug=da,protein=ta,labels=np.asarray(namesd+namest+HYPER))
    for rule,theta in weights.items():
        pred,beta=deploy(theta,(drug,d),(prot,t),y)
        pkg['weights_'+rule]=theta;pkg['dual_'+rule]=beta;pkg['out_'+rule]=pred
        if rule!='fixed':pkg['loss_'+rule]=paths[rule]
    b.save(packet,**pkg)
    dt=round(time.monotonic()-begin,3)
    b.write(receipt,dict(spec=cfg,packet=b.sha(packet),held_outcomes=False,seconds=dt))
    if cell%4==0:b.log('PREDICTED',sd,cell,mode,repeat,n,len(j),dt)
    return dt

def check_grad():
    rng=np.random.default_rng(714)
    def toy(k):
        x=rng.normal(size=(k,19,7))
        return x@x[:,:12].transpose(0,2,1)/7
    g=np.arange(19)//3;h=np.arange(19)%3
    inputs=(toy(3),toy(4),g[:,None]==g[:12],h[:,None]==h[:12])
    y=np.sign(rng.normal(size=12))
    duel=pairs(np.array([1,-1,-1,1,-1,1,1]),g[12:],h[12:])
    z=np.r_[rng.normal(size=7),BASE]
    for loss in LOSSES:
        f=lambda v:episode(v,inputs,y,duel,loss)
        value,grad=f(z)
        d=np.eye(len(z))*1.e-5
        exact=np.array([(f(z+v)[0]-f(z-v)[0])/2.e-5 for v in d])
        np.testing.assert_allclose(grad,exact,atol=1.e-7,rtol=1.e-5)
        b.log('GRADIENT',loss,value,float(np.max(abs(grad-exact))))
def run(tag,dest,atlas,arms,repeat,steps,start='0',stop='96',slots='1'):
    global DEST,DATA,CODE,PIN,AUXPIN,VIEWS,AUX
    check_grad()
    VIEWS,PIN=b.views(tag,DRUG+PROT)
    assert PIN==AXES[tag]
    AUX,AUXPIN=unpack(tag,atlas)
    DATA={sd:b.pack(tag,sd)for sd in b.SEEDS}
    CODE=b.sha(Path(__file__))
    DEST=ROOT/'models/crossed'/dest/tag
    DEST.mkdir(exist_ok=True,parents=True)
    indices=range(int(start),int(stop))
    selected=list(indices)[int(os.environ.get('SLOT',1))-1::int(slots)]
    assert selected and 0<=min(selected)<=max(selected)<96 and set(arms.split(','))<=set(MODES)
    tasks=[(b.SEEDS[j//16],j%16,mode,r,int(steps))for r in range(int(repeat))
                for j in selected for mode in arms.split(',')]
    limit=min(len(tasks),max(1,b.THREADS//2))
    b.log('START',tag,len(tasks),limit,CODE)
    with threadpool_limits(1):
        with ProcessPoolExecutor(max_workers=limit,mp_context=mp.get_context('fork'))as pool:
            values=list(pool.map(fit,tasks,chunksize=1))
    b.log('CLOSED',len(values),sum(values),max(values))
if __name__=='__main__':run(*sys.argv[1:])
