"""Logistic random effects and crossed rankings under dual cluster exclusion.

Fit all loss mixtures to the same train-only kernel. One Cholesky
factorisation bounds the curvature for every ranking contrast in a family.
Random intercepts apply only to training rows. New drug and receptor clusters
have zero shared intercepts with every retained training row.
"""
import os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import softplus
import base20 as b
from variance22 import SIGNATURE,DRUG,PROT

ROOT=Path(os.environ['XXII'])
RECIPES=['single','balanced','drug','protein','conditional','within','tempered']
# Point, within-compound, within-target. The last arm uses cluster weights.
MIX=np.array([[1,0,0],[1,0,0],[.20,1.,0],[.20,0,1.],[.45,.50,.50],[.07,.62,.62],[.8,.24,.24]],'f')
MODES=['chemistry','plain','mixed','rotated','pairs','functional']
def tensor(x,device,dtype=torch.float32):return torch.as_tensor(x,device=device,dtype=dtype)
def idx(x,device):return tensor(x,device,torch.long)

def duel(axis,y,rng,max_pairs=80):
    order=np.argsort(axis,kind='stable')
    cuts=np.r_[0,np.flatnonzero(np.diff(axis[order]))+1,len(axis)]
    first=[];second=[];ws=[]
    for l,r in zip(cuts[:-1],cuts[1:]):
        if r-l<2:continue
        ids=order[l:r]
        aa=ids[y[ids]>0];bb=ids[y[ids]==0]
        n=len(aa)*len(bb)
        if n==0:continue
        selection=np.arange(n)if n<=max_pairs else rng.choice(n,max_pairs,replace=False)
        first.extend(aa[selection//len(bb)]);second.extend(bb[selection%len(bb)])
        ws.extend([1./len(selection)]*len(selection))
    assert first
    w=np.array(ws,'f');w*=len(y)/w.sum()
    return np.asarray(first),np.asarray(second),w

def balance(z,i):
    def by(k):
        _,back,count=np.unique(z[k][i],return_inverse=True,return_counts=True)
        v=count[back]**(-.65)
        return v/v.mean()
    return [.5*by('drug')+.5*by('t'),np.sqrt(by('dc')*by('tc'))]
def objectives(z,i,seed,device):
    y=z['y'][i].astype('f')
    assert len(y)==len(i)and set(y)=={0.,1.}
    rng=np.random.default_rng(seed+83)
    a,w=balance(z,i)
    point=np.broadcast_to(MIX[:,0],(len(y),len(MIX))).copy()
    point[:,1]*=a
    point[:,-1]*=w/w.mean()
    point=np.minimum(point,4.)
    degree=.25*point
    contrast=[]
    for j,name in enumerate(['drug','t'],1):
        pos,neg,scale=duel(z[name][i],y,rng)
        # Bound the contribution per edge and retain both endpoints.
        weight=np.minimum(scale[:,None],4.)*MIX[:,j]
        np.add.at(degree,pos,weight*.5)
        np.add.at(degree,neg,weight*.5)
        contrast.append((idx(pos,device),idx(neg,device),tensor(weight,device)))
    return (tensor(y[:,None],device),tensor(point,device),contrast,tensor(degree.max(1).clip(.05),device))

def loss_gradient(f,obj):
    y,weight,contrasts,upper=obj
    g=weight*(f.sigmoid()-y)
    loss=((softplus(f)-f*y)*weight).sum(0)
    for a,b0,w in contrasts:
        delta=f[b0]-f[a]
        diff=w*delta.sigmoid()
        g.index_add_(0,b0,diff)
        g.index_add_(0,a,-diff)
        loss+=(softplus(delta)*w).sum(0)
    return loss,g

def solve(K,obj,steps):
    # For a coefficient a, gradient = K(a+g). Point curvature <= 1/4.
    # For an edge use (v_i-v_j)^2 <= 2(v_i^2+v_j^2). The common
    # majoriser in coefficient space is K+K diag(upper) K.
    n=len(K)
    root=obj[-1].sqrt()[:,None]
    h=(K*root)*root.T
    h.diagonal().add_(1.)
    factor=torch.linalg.cholesky(h)
    del h
    a=K.new_zeros((n,len(RECIPES)))
    best=a.clone()
    bestval=K.new_full((len(RECIPES),),float('inf'))
    path=[];extrap=a.clone()
    for j in range(steps+1):
        u=K@extrap
        loss,g=loss_gradient(u,obj)
        value=loss+.5*(extrap*u).sum(0)
        better=value<bestval
        best=torch.where(better,extrap,best)
        bestval=torch.minimum(bestval,value)
        if j%10==0 or j==steps:path.append(value/n)
        direction=root*torch.cholesky_solve((extrap+g)/root,factor)
        new=extrap-direction
        acceleration=j/(j+3.)
        extrap=new+acceleration*(new-a)
        a=new
    f=K@best
    _,residual=loss_gradient(f,obj)
    err=(residual+best)
    scale=(K@err*err).sum(0).clamp_min(0).sqrt()/n**.5
    report=torch.cat([torch.stack(path),bestval[None]/n,scale[None]],0)
    assert torch.isfinite(report).all()and torch.all(bestval<path[0]*n)
    return best,report

def normals(v,refs):
    valid=v.abs().sum(1)>1.e-7
    live=refs[valid[refs]]
    if len(live)<3:return torch.zeros_like(v)
    mean=v[live].mean(0)
    std=v[live].std(0)
    x=(v-mean)/(std+.25*std.mean()).clamp_min(1.e-6)
    x=x.clamp(-5.,5.)*valid[:,None]
    return torch.nn.functional.normalize(x,dim=1,eps=1.e-5)

def lift(views,fields,ids,n,rng,rotated=False):
    device=next(iter(views.values())).device
    keys,inverse=np.unique(ids,return_inverse=True)
    train=np.unique(inverse[:n])
    u=keys.copy()
    landmark=rng.choice(train,min(len(train),768),replace=False)
    if rotated:
        # No test member supplies even an unlabelled training coordinate.
        held=np.setdiff1d(np.arange(len(keys)),train)
        for block in [train,held]:u[block]=u[rng.permutation(block)]
    coords=idx(u,device);ref=idx(train,device)
    pivot=idx(u[landmark],device)
    bank={}
    for name,ks in fields.items():
        gram=0.
        for k in ks:
            if k=='properties':v=views[k][coords]
            else:v=views[k][coords[:,None],pivot[None,:]]
            r=normals(v,ref)
            # Smooth shared variation and local excess similarity.
            y=torch.nn.functional.normalize(r.clamp_min(0.).square(),dim=1,eps=1.e-7)
            gram=gram+(.63*(r@r.T)+.37*(y@y.T))/len(ks)
        bank[name]=gram
    row=idx(inverse,device)
    return bank,row,u

def expand(k,r,n):
    return k.index_select(0,r).index_select(1,r[:n])

def components(z,i,j,views,seed):
    ids=np.r_[i,j];n=len(i)
    d,dx,_=lift(views,DRUG,z['drug'][ids],n,np.random.default_rng(seed))
    p,px,_=lift(views,PROT,z['t'][ids],n,np.random.default_rng(seed+7))
    r,rx,u=lift(views,PROT,z['t'][ids],n,np.random.default_rng(seed+7),True)
    # Favour chemistry for the marginal term and localised agreement for
    # transferable contrasts. Entrywise powers preserve positive semidefiniteness.
    kd=.44*d['chem']+.44*d['graph']+.12*d['physchem']
    sim=expand(kd,dx,n)
    del d,kd
    shared={}
    for name,s,c in [('full',p,px),('rotated',r,rx)]:
        kt=.38*s['sequence']+.32*s['language']+.15*s['pocket']+.15*s['function']
        shared[name]=expand(kt,c,n)
    kb=.58*p['function']+.42*p['pocket']
    shared['functional']=expand(kb,px,n)
    nuisance=sim.new_zeros((n,n))
    for key,size in [('drug',.56),('dc',.70),('t',.55),('tc',.52)]:
        v=idx(z[key][i],sim.device)
        nuisance.add_(v[:,None]==v[None,:],alpha=size)
    mapping=b.digest(u)
    return sim,shared,nuisance,mapping

def kernel(mode,d,p,nuisance,n):
    kd=.70*d+.30*d.square()
    if mode=='chemistry':
        parts=[kd*.91]
    else:
        prot=p[mode]if mode in ('rotated','functional')else p['full']
        kp=.8*prot+.20*prot.square()
        if mode=='pairs':weight=(.14,.12,1.35)
        elif mode=='functional':weight=(.72,.12,.64)
        else:weight=(.79,.24,.58)
        parts=[weight[0]*kd,weight[1]*kp,weight[2]*d*prot]
    K=sum(x[:n]for x in parts)+.18
    # Exact symmetrisation gives the triangular solver a single covariance.
    K=.5*(K+K.T)
    K.diagonal().add_(.0015)
    if mode not in ('plain','chemistry'):K.add_(nuisance)
    return K,[x[n:].contiguous().clone()for x in parts]

def fit(z,i,j,views,seed,arms,steps):
    b.disjoint(z,i,j)
    d,prot,nuisance,signature=components(z,i,j,views,seed)
    obj=objectives(z,i,seed,d.device)
    result={'permutation':signature}
    for mode in arms:
        k,parts=kernel(mode,d,prot,nuisance,len(i))
        blend,audit=solve(k,obj,steps)
        resolved=[p@blend for p in parts]
        if mode=='chemistry':resolved.extend([torch.zeros_like(resolved[0])]*2)
        scores=torch.stack(resolved+[(.18*blend.sum(0))[None,:].expand(len(j),-1)],2)
        assert torch.isfinite(scores).all()
        result[mode]=scores.cpu().numpy()
        result[mode+'_trace']=audit.cpu().numpy()
        result[mode+'_dual']=blend.cpu().numpy()
        del k,parts
    return result

def run(tag,name,spec,rep,steps,start,end):
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    keys=[k for field in (DRUG,PROT)for arr in field.values()for k in arr]
    raw,stamp=b.views(tag,keys)
    assert stamp==SIGNATURE[tag]
    views={k:tensor(np.array(v,dtype='f',copy=True),'cuda')for k,v in raw.items()}
    assert all(torch.isfinite(t).all()for t in views.values())
    dest=ROOT/'models/crossed'/name/tag
    dest.mkdir(exist_ok=True,parents=True)
    codes={f:b.sha(Path(__file__).with_name(f))for f in ['profile22.py','variance22.py','base20.py']}
    arms=spec.split(',')
    assert len(set(arms))==len(arms) and set(arms)<=set(MODES)
    b.log('START',torch.cuda.get_device_name(),torch.__version__,tag,spec,rep)
    for m in range(start,end):
        sd=b.SEEDS[m//16];c=m%16;seed=int((sd+c*87647+rep*45491)%2147483647)
        z=b.pack(tag,sd)
        i,j=b.cut(z['fold'],c)
        b.disjoint(z,i,j)
        packet=dest/f'{sd}_{c}_{rep}.npz'
        record=packet.with_suffix('.json')
        cfg=dict(codes=codes,arms=arms,recipe=RECIPES,axis=stamp,allocation=sd,
           rectangle=c,rep=rep,seed=seed,steps=steps,training=b.digest(i),label=b.digest(z['y'][i]),evaluation=b.digest(j))
        if record.is_file():
            card=b.get(record)
            assert card['cfg']==cfg and b.sha(packet)==card['data']
            continue
        t=time.monotonic()
        values=fit(z,i,j,views,seed,arms,steps)
        b.save(packet,i=i,j=j,**values)
        b.write(record,dict(cfg=cfg,data=b.sha(packet),uses_held_labels=False,job=os.environ['PBS_JOBID'],
                   version=torch.__version__,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),
                   seconds=time.monotonic()-t,release=os.environ['REL']))
        b.log('OK',tag,m,round(time.monotonic()-t,3),float(max(values[m+'_trace'][-1].max()for m in arms)))
if __name__=='__main__':
    run(*sys.argv[1:4],*map(int,sys.argv[4:]))
