"""Independent Prediction with optional pair moments. NumPy only.

An already fitted per-query input corresponds to one molecule, with at
most 48 distinct protein candidates. IDs are only for matching scores and
returning predictions. No outcome, study, compound, cohort or split fields
are accepted. All rules use the same admitted catalogue.
"""
import numpy as np
D=np.r_[np.ones(12,bool),np.zeros(12,bool),np.ones(24,bool)]
L=48;K=10

def take(a,j):return np.take_along_axis(a,j,axis=1)
def sigmoid(x):return 1./(1.+np.exp(-np.clip(x,-30.,30.)))
def logp(p):return np.log(np.clip(p,1.e-6,1.))
def head(x):return np.argsort(-x,axis=1,kind='stable')[:,:K]
def role_head(x,on):return head(np.where(on,x,-np.inf))
def merge(b,ids,left,right):
 top=np.where(b,take(left,(b.cumsum(1)-1).clip(0)),take(right,((~b).cumsum(1)-1).clip(0)))
 return take(ids,top)
def positions(ids,a):
 mask=(ids[:,:,None]==a[:,None,:])&(ids[:,:,None]>=0)
 if not (mask.sum(1)==1).all():raise ValueError('Missing or duplicate nominee')
 return mask.argmax(1)
def credit(ids,v,k=.6):
 idx=positions(ids,v);a=np.zeros_like(ids,'f')
 np.put_along_axis(a,idx,(np.arange(1.,v.shape[1]+1)**(-k))[None],1)
 return a

def interleave(d,t,joint,limit=8):
 """Solve the two-prefix ordering exactly for a reciprocal-rank utility.

 An active at rank r contributes 1/r plus 1/r for each previous active.
 Conditional denominators are approximated by a common constant per query.
 For candidates from the same role, use products of marginal scores.
 For the opposite roles, use the specified pair moments.
 """
 n,k=d.shape
 assert t.shape==d.shape and joint.shape==(n,k,k)
 assert 0<=limit<=k
 # For a new direct candidate, the expected preceding transfer positives
 # are the partial sums over transfer order. Reverse roles for its converse.
 gain_d=d*(1.+d.cumsum(1)-d)
 gain_t=t*(1.+t.cumsum(1)-t)
 dc=joint.cumsum(2)
 tc=joint.cumsum(1)
 scores=np.full((n,k+1,k+1),-np.inf,dtype='f')
 choices=np.zeros((n,k+1,k+1),bool)
 scores[:,0,0]=0.
 for r in range(1,k+1):
  for q in range(min(limit,r)+1):
   a=r-q
   place_d=-np.inf if a==0 else scores[:,a-1,q]+(gain_d[:,a-1]+(dc[:,a-1,q-1]if q else 0.))/r
   place_t=-np.inf if q==0 else scores[:,a,q-1]+(gain_t[:,q-1]+(tc[:,a-1,q-1]if a else 0.))/r
   scores[:,a,q]=np.maximum(place_d,place_t)
   choices[:,a,q]=place_d>place_t
 idx=np.arange(min(limit,k)+1)
 end=scores[:,k-idx,idx].argmax(1)
 optimum=scores[np.arange(n),k-end,end]
 route=np.zeros((n,k),bool)
 for r in range(k,0,-1):
  is_direct=choices[np.arange(n),r-end,end]
  route[:,r-1]=is_direct
  end=end-(~is_direct)
 assert not end.any()
 return route,optimum

def fused_signals(ids,first,union,neural):
 n=len(ids)
 # Map three calibrated LightGBM task estimates to candidate identity.
 # Direct chemistry additions outside the two earlier 12-lists are still
 # scored by the set model. Zero weight means absent from a given teacher.
 count=np.zeros((n,L),'f');sum_y=np.zeros((n,L,3),'f')
 for mult,(targets,values)in enumerate((first,union),1):
  where=positions(ids,targets.reshape(n,24))
  assert values.shape==(n,2,12,3)
  assert np.isfinite(values).all()and values.min()>=0 and values.max()<=1
  rows=np.arange(n)[:,None]
  count[rows,where]+=mult
  sum_y[rows,where]+=values.reshape(n,24,3)*mult
 have=count>0
 t=sum_y/np.maximum(count[:,:,None],1.)
 a,b,c=np.moveaxis(t,-1,0)
 base=.82*a*b+.18*c
 risk=1.-b
 if neural is None:
  return base,risk,have,base,risk,base
 z=neural.astype('f')
 assert z.shape==(n,L,4)and np.isfinite(z).all()
 a,b,c=np.moveaxis(sigmoid(z[:,:,:3]),-1,0)
 predicted=.58*a*b+.42*c
 priority=np.exp(np.clip(z[:,:,3],-15.,0.))
 return base,risk,have,predicted,1.-b,priority

def adjusted(ids,prior,base,combined,sharp,first,union,nearest,neural,aux):
 n=len(ids);active=ids>=0
 assert ids.shape==(n,L)and prior.shape==ids.shape
 assert nearest.shape==(n,)and np.isfinite(nearest).all()
 assert (active[:,:24]).all() and (prior[active]>=1).all()
 p,weak,seen,hit,exclusion,listwise=fused_signals(ids,first,union,neural)
 credit0=credit(ids,base,.55)
 chemistry=.7*credit(ids,combined)+.3*credit(ids,sharp)
 sharpness=(combined[:,0]==sharp[:,0]).astype('f')
 definite=sigmoid((nearest-.415)*17.)*(.6+.4*sharpness)
 rank=np.log(prior.astype('f').clip(1))
 active &= seen if neural is None else True
 # Both tasks keep their original calibration scale. A set score refines
 # its own role before the two sides compete. The first probability is
 # the unadjusted teacher score and acts as a conservative reference.
 lz=logp(p)
 zs=np.zeros_like(p,dtype='f')
 for group in (D,~D):
  mask=seen&group[None]
  def maximum(z):return np.max(np.where(mask,z,-np.inf),1,keepdims=True)
  alt=.67*logp(hit)+.33*logp(listwise)
  value=alt-maximum(alt)+maximum(lz)
  zs[:,group]=value[:,group]
 if neural is None:zs=lz
 raw=np.where(seen,.55*lz+.45*zs,zs-1.6)
 r=np.where(seen,.7*weak+.3*exclusion,exclusion)
 # Spurious very low sign scores matter most among observed candidates.
 raw-=np.where(D[None,:],1.35,.40)*r
 raw-=np.where(D[None,:],.08,.24)*rank
 raw+=.42*credit0
 raw=np.where(active,raw,-np.inf)
 support=np.where(D[None,:],p,0.).max(1)
 if aux is None:aux=np.zeros((n,5),'f')
 return dict(raw=raw,chem=chemistry,anchor=credit0,near=definite.astype('f'),support=support,
        aux=aux.astype('f'),seen=seen,valid=active,neural=neural is not None)

def priorities(ctx,chemistry=1.2,chem_switch=3.,offset=1.6,anchor=0.,relative=1.,coassist=0.,pair=None):
 raw=ctx['raw'];support=ctx['support'];near=ctx['near'];aux=ctx['aux']
 known=np.where(D[None,:],raw,-np.inf)
 unknown=np.where(~D[None,:],raw,-np.inf)
 sharpen=(chemistry+chem_switch*near)[:,None]*ctx['chem']+anchor*ctx['anchor']
 adjusted=known+sharpen
 adjusted+=known.max(1,keepdims=True)-adjusted.max(1,keepdims=True)
 bias=offset-relative*np.minimum(2.,3.4*support)-.45*near
 if ctx['neural']:bias+=.68*(aux[:,1]-aux[:,0])
 novel=unknown+bias[:,None]+.40*anchor*ctx['anchor']
 z=np.where(D[None,:],adjusted,novel)
 if pair is not None and coassist:
  evidence=np.column_stack((pair.max(2),pair.max(1)))
  z[:,:24]+=coassist*np.log1p(60*evidence)
 return z

def choices(ids,z,paired=None,cap=8,pair_wt=1.):
 a,b=role_head(z,D[None,:]),role_head(z,~D[None,:])
 # Descending marginal scores set the two role-specific prefix orders.
 sd,st=take(z,a),take(z,b)
 assert np.isfinite(sd).all()and np.isfinite(st).all()
 d=sigmoid(sd);t=sigmoid(st)
 independent=d[:,:,None]*t[:,None,:]
 both=independent
 if paired is not None:
  assert paired.shape==(len(ids),12,12)
  ix=a[:,:,None];jx=b[:,None,:]-12
  assert ((jx>=0)&(jx<12)).all()
  co=paired[np.arange(len(ids))[:,None,None],np.minimum(ix,11),jx]
  # Clip joint estimates to the probability bounds for the two marginals.
  # Chemical additions have no pair model and use the independence baseline.
  lower=np.maximum(0.,d[:,:,None]+t[:,None,:]-1.)
  upper=np.minimum(d[:,:,None],t[:,None,:])
  moment=np.where(ix<12,np.clip(co,lower,upper),independent)
  both=(1.-pair_wt)*independent+pair_wt*moment
 role,value=interleave(d,t,both,cap)
 return merge(role,ids,a,b),role,value


# Registered contrasts. The three moment rules share the same marginal
# probabilities and prefix orders. Additional policies vary the ordering.
def propose(ids,prior,base,combined,sharp,first,union,nearest,direct,
            neural=None,aux=None,pair=None,pair_control=None):
 n=len(ids)
 valid=ids>=0
 assert np.array_equal(direct[ids[valid]],np.broadcast_to(D,ids.shape)[valid])
 assert direct[combined].all()and direct[sharp].all()
 ctx=adjusted(ids,prior,base,combined,sharp,first,union,nearest,neural,aux)
 a=priorities(ctx)
 result={}
 def policy(key,z,p=None,cap=8):
  result[key]=choices(ids,z,p,cap)[0]
 policy('independence',a)
 if pair_control is not None:policy('candidate_only',a,pair_control)
 if pair is not None:policy('coactivity',a,pair)
 policy('evidence',priorities(ctx,1.65,2.,2.1,.38,1.20),pair)
 policy('families',priorities(ctx,1.05,.6,2.48,.22,.90,.20,pair),pair)
 policy('reliability',priorities(ctx,2.5,4.8,1.74,.26,1.38,.18,pair),pair,7)
 policy('guard',priorities(ctx,2.6,6.0,.98,.60,1.55,.10,pair),pair,6)
 policy('analogues',priorities(ctx,5.8,6.5,1.5,.30,1.,.15,pair),pair)
 if pair is not None:
  strong=priorities(ctx,1.35,2.,1.9,.30,.85,.45,pair)
  policy('pairs',strong,pair)
  pairfree=priorities(ctx,1.35,2.,1.9,.30,.85,.45,pair_control)
  policy('pairs_unlinked',pairfree,pair_control)
 on=direct[base];right=role_head(a,~D[None,:])
 fixed=merge(on,ids,role_head(a,D[None,:]),right)
 result['fixed_counts']=fixed
 result['fixed_direct']=np.where(on,base,fixed)
 # Preserve absolute positions assigned by the adaptive interleaving,
 # while using the original chemical combination order for direct entries.
 live=direct[result['independence']]
 result['direct_prior']=np.where(live,take(combined,(live.cumsum(1)-1).clip(0)),result['independence'])
 for title,w in result.items():
  assert w.min()>=0 and w.max()<len(direct)
  assert w.shape==(n,K) and (np.diff(np.sort(w,axis=1),axis=1)>0).all()
 return result

