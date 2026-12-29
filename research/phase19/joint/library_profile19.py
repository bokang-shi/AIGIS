"""Portable Joint Prediction features for a supplied library.

The graph is from library_graph19.search. Native slots 0–2636, calibrated
per-slot logits and each molecule's Independent ten come from the caller.
These functions accept no assay labels, pre-existing Joint lists, fold
assignments, study names, benchmark IDs or local runtime paths.
"""
from types import SimpleNamespace as Box
import numpy as np
from scipy.sparse import diags
from scipy.special import expit
from library_direct19 import features,alternative,at,slots,take,verify,scatter,signed,ids

KEYS=('active','weak','observed','conditional','residual','rank')
WIDTH=36

def lookup(native,candidates,x,absent=-18.):
    s=slots(native,candidates)-1
    return np.where(s<native.shape[1],take(x,s.clip(0,native.shape[1]-1)),absent)
def ranks(x,valid):
    q=np.argsort(-np.where(valid,x,-np.inf),axis=1,kind='stable')
    return 1+np.argsort(q,axis=1,kind='stable')
def prepared(app,g,primary,native,v):
    verify(all(k in v and native.shape==v[k].shape and np.isfinite(v[k][native>=0]).all()for k in KEYS),
           'Missing or invalid native logits')
    t=features(app,g,primary,native,v['active'],v['weak'])
    # Keep every existing decision in the competition, then admit additional
    # candidates based on the strongest unassisted, direct and transferred signals.
    c=t.candidates
    left,right=alternative(t,'strong')
    activity=lookup(native,c,v['active'])
    broad=lookup(native,c,v['observed'])
    rough=np.maximum.reduce((left,right,.40*activity+.16*broad,t.rank+t.nomination+.4*t.evidence))
    utility=np.where(t.rank>=-np.log(10.01),t.rank+200.,rough)
    selected=np.argsort(-np.where(c>=0,utility,-np.inf),axis=1,kind='stable')[:,:WIDTH]
    y=take(c,selected)
    verify(np.array_equal(y[:,:10],primary),'Missing an Independent target')
    ids(y,app.ok)
    r=np.arange(len(c))[:,None]
    frame={k:take(getattr(t,k),selected)for k in ('rank','nomination','prior','evidence','empirical','biology')}
    frame.update(admission=take(left,selected),ordering=take(right,selected))
    return y,frame,t.panel[r,selected],t.bio[r,selected]
def adjusted_weights(w,power):
    y=w.power(power)
    z=(diags(1./y.sum(1).A1.clip(1.e-25))@y).tocsr()
    z.sort_indices()
    return z
def build(app,g,primary,native,v):
    y,f,panel,bio=prepared(app,g,primary,native,v)
    valid=y>=0
    n=len(y)
    row=np.arange(n)[:,None]
    own=(native>=0)
    index=slots(native,y)
    f['native']=index
    f['stored']=index<=native.shape[1]
    f['first_native']=index==1
    for k in KEYS:
        z=lookup(native,y,v[k])
        f[k]=z
        f[k+'_relative']=z-np.max(np.where(valid,z,-np.inf),axis=1,keepdims=True)
        f[k+'_position']=ranks(z,valid)
    a,b=expit(v['active']),expit(v['weak'])
    seen=expit(v['observed'])
    likelihood=expit(v['conditional'])
    votes=app.votes(primary,native,a,b)
    base=app.project(votes,y)
    f.update(empirical_active=panel[:,:,0],empirical_weak=panel[:,:,1],
             similar_active=bio[:,:,0],similar_weak=bio[:,:,1],
             personal_active=base[:,:,0],personal_weak=base[:,:,1],personal=signed(base))
    # Peer summaries at three scales. Effective sample size is computed
    # after normalization. The sharp view emphasizes the closest molecules.
    w=g.weights
    f.update(trust=g.trust[:,None],closest=g.nearest[:,None],density=g.exposure[:,None],
             count=g.actual[:,None],concentration=w.power(2).sum(1).A)
    channels={'active':scatter(native,a),'weak':scatter(native,b),'observed':scatter(native,seen),
              'conditional':scatter(native,likelihood),'native':scatter(native,np.ones_like(a)),
              'top':scatter(primary,np.ones((1,10),'f')),
              'one':scatter(primary[:,:1],np.ones((1,1),'f')),
              'display':scatter(primary,np.arange(1,11,dtype='f')**-1.2)}
    for name,q in [('spaced',w),('sharp',adjusted_weights(w,4)),('flat',adjusted_weights(w,.05))]:
        for k,m in channels.items():
            if name!='spaced' and k not in ('one','active','weak','top','display'):continue
            z=at(q@m,y)
            f[name+'_'+k]=z
        for k in ('active','display','one'):
            z=f[name+'_'+k]
            f[name+'_'+k+'_gap']=z-z.max(1,keepdims=True)
        f[name+'_balance']=np.log((.02+f[name+'_active'])/(.02+f[name+'_weak']))
    for k,m in channels.items():
        if k in ('active','weak','display'):
            value=f['spaced_'+k]
            f['variation_'+k]=np.maximum(at(w@m.power(2),y)-value**2,0.)
            f['delta_'+k]=value-at(m,y)
    f['precision']=f['spaced_one']/f['spaced_top'].clip(.0001)
    for k in ('observed','active','weak','conditional'):
        value=f['spaced_'+k]
        f['conditional_'+k]=value/f['spaced_native'].clip(.0001)
    for k in ('active','weak','observed'):
        z=np.where(own,expit(v[k]),0.)
        f['burden_'+k]=z.sum(1,keepdims=True)
        f['peers_'+k]=w@f['burden_'+k]
        f['top_'+k]=z.max(1,keepdims=True)
    f['latent']=f['spaced_observed']*f['conditional_conditional']
    for k in ('admission','ordering','personal','spaced_active','spaced_display','spaced_weak','spaced_observed'):
        x=f[k]
        f[k+'_position']=ranks(x,valid)
        f[k+'_separation']=x-x[:,0:1]
    for k in ('spaced_active','spaced_display','spaced_weak','spaced_observed'):
        z=f[k]
        f[k+'_concentration']=((z**2).sum(1,keepdims=True)/(z.sum(1,keepdims=True)**2).clip(.001))
    names=tuple(f)
    design=np.empty((*y.shape,len(names)),dtype='f2')
    for j,k in enumerate(names):design[:,:,j]=f[k]
    verify(np.isfinite(design).all(),'Nonfinite feature')
    return Box(candidates=y,features=design,names=names,trust=g.trust,
               independent=primary,backup=f['ordering'],admission=f['admission'])
