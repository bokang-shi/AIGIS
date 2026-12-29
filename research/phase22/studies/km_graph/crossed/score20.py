"""Paired source-only readout shared with the Phase XIX studies.

The three routines retain the archived estimators and unit of analysis.
"""
import numpy as np
import cluster19,coldmetric
from reference19 import SEEDS,save,sha,table
METRIC=("auroc","ap","within_drug","pairs_drug","within_protein","pairs_protein")

# From paired_read19.py at SHA-256 c614b08baa72f0ac0e1f5f3ed3d6d4f6308c6bb92b86abdb12039be28dfd928a
def levels(y,drug,t,cell,x,cuts):
 n=len(y);m=len(x.T);inf=np.zeros((n,m,2),'d')
 value=coldmetric.assess(dict(y=y,drug=drug,t=t),x,ids=cell)
 assert len(value)==16 and np.isfinite(value[:,:,:2]).all()
 for j in range(16):
  q=np.flatnonzero(cell==j)
  inf[q]=cluster19.influence(y[q],x[q])/16
 sub=[]
 for k,v in cuts.items():
  rs=[];nobs=npos=0
  for j in range(16):
   ix=np.flatnonzero((cell==j)&v)
   if len(ix)<10 or len(np.unique(y[ix]))<2:continue
   rs.append(coldmetric.curves(y[ix],x[ix]).T);nobs+=len(ix);npos+=int(y[ix].sum())
  if rs:sub.append((k,len(rs),nobs,npos,np.mean(rs,0)))
 return value,inf,sub
def effect(u,wt):
 z=np.unique(np.column_stack((u['dc'],u['tc'])),axis=0,return_inverse=True)[1].ravel()
 vx,vy,vxy=[cluster19.scatter(key,wt)for key in [u['dc'],u['tc'],z]]
 return 1.96*np.sqrt(np.maximum(np.maximum(vx,vy),vx+vy-vxy))

# From portfolio19.py at SHA-256 d783c34e80053877d2814cdaac2d98b20d89550c3f22599b51e5738f316be4a1
def axis(y,x,entity,unit,other):
 # Macro and micro comparisons. Two additive derivatives, holding fixed the other axis.
 # Macro: one vote per mixed entity. The derivative for an individual endpoint
 # is its sum of deviations from its own entity's win rate divided by its pair count.
 n,m=x.shape;order=np.argsort(entity,kind='stable')
 _,begin,count=np.unique(entity[order],return_index=True,return_counts=True)
 a=y[order];pos=np.add.reduceat(a.astype('i8'),begin)
 hits=pos*(count-pos);valid=np.flatnonzero(hits>0)
 assert len(valid)
 row=order[begin[valid]];l=[];r=[]
 for j in valid:
  ids=order[begin[j]:begin[j]+count[j]]
  p=ids[y[ids]==1];q=ids[y[ids]==0]
  assert not np.ptp(unit[ids])
  l.append(np.repeat(p,len(q)));r.append(np.tile(q,len(p)))
 l=np.concatenate(l);r=np.concatenate(r)
 h=hits[valid];ix=np.repeat(np.arange(len(h)),h)
 wins=.5+.5*np.sign(x[l]-x[r])
 total=np.add.reduceat(wins,h.cumsum()-h,axis=0)
 macro=total/h[:,None];mean=macro.mean(0);micro=total.sum(0)/len(l)
 first=np.zeros((n,m,2));second=np.zeros_like(first)
 first[row,:,0]=(macro-mean)/len(h)
 first[row,:,1]=(total-h[:,None]*micro)/len(l)
 terms=np.stack([(wins-macro[ix])/h[ix,None]/len(h),(wins-micro)/len(l)],axis=2)
 for side in (l,r):np.add.at(second,side,terms)
 np.testing.assert_allclose(first.sum(0),0,atol=1.e-9)
 np.testing.assert_allclose(second.sum(0),0,atol=1.e-9)
 return np.column_stack([mean,micro]),first,second,(len(h),len(l))

# From selection_read19.py at SHA-256 379d393c33de9c2b2cb91947aff8d22af2d1ea969994334efa63b278ed6644e9
def evaluate(tag,data,dst,side,bases,save_fields=()):
 names=[];perf=[];agg=None;hist=[];by=[];examples=[];support=[];saved={}
 for sd in SEEDS:
  z,scores=data[sd]
  if not names:names=list(scores)
  assert names==list(scores)
  x=np.column_stack(list(scores.values()));assert np.isfinite(x).all()
  y=z['y'];fold=z['fold'];vals,inf,_=levels(y,z['drug'],z['t'],fold,x,{})
  flux=np.zeros((len(x),len(names),10),'d');flux[:,:,:2]=inf
  for j in range(16):
   q=np.flatnonzero(fold==j)
   for h,(k,u,v) in enumerate([('drug','dc','tc'),('t','tc','dc')]):
    estimates,g,l,(mixed,pairs)=axis(y[q],x[q],z[k][q],z[u][q],z[v][q])
    np.testing.assert_allclose(estimates,vals[j,:,2+2*h:4+2*h],atol=1.e-12)
    flux[q,:,2+4*h:4+4*h]=g/16
    flux[q,:,4+4*h:6+4*h]=l/16
    support.append(dict(seed=sd,cell=j,axis=k,rows=len(q),mixed=mixed,pairs=pairs))
  if agg is None:agg=np.zeros_like(flux)
  agg+=flux/len(SEEDS)
  perf.append(vals.mean(0))
  for k,row in zip(names,perf[-1]):by.append(dict(seed=sd,method=k,**dict(zip(METRIC,row))))
  if save_fields:
   saved[str(sd)]=x[:,[names.index(k)for k in save_fields]]
   saved['fold'+str(sd)]=fold
  print('SCORED',side,sd,len(y),flush=True)
 points=np.stack(perf)
 for k,row in zip(names,points.mean(0)):hist.append(dict(cohort=tag,panel=side,method=k,n=len(y),positive=int(y.sum()),**dict(zip(METRIC,row))))
 for k in bases:
  i=names.index(k);d=agg-agg[:,i:i+1]
  half=[effect(z,d[:,:,:2])]
  for h,(u,v) in enumerate([('dc','tc'),('tc','dc')]):
   a0,b0=2+4*h,4+4*h
   half.append(1.96*np.sqrt(cluster19.scatter(z[u],d[:,:,a0:b0])+cluster19.scatter(z[v],d[:,:,b0:b0+2])))
  bounds=np.column_stack(half)
  for j,name in enumerate(names):
   if i==j:continue
   row=dict(method=name,reference=k)
   for k0,col in enumerate(METRIC):
    ds=points[:,j,k0]-points[:,i,k0];est=ds.mean()
    row.update({col:est,col+'_lo':est-bounds[j,k0],col+'_hi':est+bounds[j,k0],col+'_positive':int((ds>0).sum())})
   examples.append(row)
 files={}
 for key,rows in [('summary',hist),('seeds',by),('comparisons',examples),('support',support)]:
  f=dst/(key+'.tsv');table(f,rows);files[f.name]=sha(f)
 if save_fields:
  f=dst/'forecasts.npz';save(f,names=np.array(save_fields),**saved);files[f.name]=sha(f)
 return files
