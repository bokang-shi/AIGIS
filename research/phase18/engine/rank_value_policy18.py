"""Separate the reliability of direct attention from that of a new nomination.

The inference functions here are row local. "first" means unmeasured in the
historical bank. A crystallographic record can exist for such a protein.
"""
import numpy as np
N=20429
LEADS=('minimal_first','sure','empirical_first','shield','screen_explicit')
SOURCES=('standard','shared','projection','time_conditional')
def take(a,j):return np.take_along_axis(a,j,1)
def role(ids,risk,k):
 mask=risk[ids];idx=np.argsort(~mask,axis=1,kind='stable')[:,:k]
 return np.where(take(mask,idx),take(ids,idx),-1)
def stable_unique(ids,scores,k):
 # Collapse duplicates before truncation. In exact ties use the original
 # incoming position, independently of the numerical target identifier.
 idx=np.argsort(ids,axis=1,kind='stable');key=take(ids,idx)
 start=np.column_stack([np.ones(len(ids),bool),np.diff(key,axis=1)!=0])
 seg=start.cumsum(1)-1
 q=np.arange(len(ids))[:,None]
 z=np.zeros_like(scores);token=np.full_like(ids,-1)
 np.add.at(z,(q,seg),take(scores,idx))
 token[q,seg]=key
 address=np.full(ids.shape,ids.shape[1],'i4')
 np.minimum.at(address,(q,seg),idx)
 z=np.where(token>=0,z,-1.e6)
 j=np.lexsort((address,-z),axis=1)[:,:k]
 return take(token,j),take(z,j)
def first_lists(orders,prior,risk,site_counts,cover_counts):
 # Six different scorers often give the same proposal. Make separate
 # consensus, selective, directional and membership controls.
 n=len(orders['sure'])
 prev={name:role(orders[name],risk,5)for name in LEADS}
 for name in SOURCES:
  x=prior[name][:,:12]
  assert x.shape==(n,12)and risk[x].all()
  prev[name]=x
 weights={}
 def collect(method,parts):
  seq=[];a=[]
  for name,strength in parts:
   z=prev[name];rank=np.arange(z.shape[1],dtype='f')[None]
   if name in SOURCES:power=.92
   else:power=1.12
   v=strength/(1.+.9*rank)**power
   seq.append(z);a.append(np.broadcast_to(v,z.shape))
  ids=np.column_stack(seq);v=np.column_stack(a).astype('f')
  u,p=stable_unique(ids,v,10)
  assert (u>=0).all()and risk[u].all()
  weights[method]=(u,p)
 direct=[('minimal_first',1.),('sure',.54),('empirical_first',.59),('shared',.28),
         ('standard',.26),('projection',.17),('time_conditional',.16)]
 collect('committee',direct)
 collect('early',[('minimal_first',1.),('shared',.046)])
 collect('shared',[('shared',1.),('standard',.24),('minimal_first',.29),('time_conditional',.18)])
 collect('empirical',[('empirical_first',1.),('sure',.68),('time_conditional',.35),('standard',.23),('shared',.28)])
 collect('site',[('standard',.83),('shared',.74),('minimal_first',.55),('empirical_first',.41),('projection',.3)])
 # Conditional evidence between the two site representations. The
 # prior count ratio favours movers in a location-specific profile,
 # whereas the reverse control measures nonspecific enrichment.
 raw=np.column_stack([prev[k]for k in ('standard','shared','projection','time_conditional')])
 t=1.+np.arange(12,dtype='f')
 def vote(layer,b):
  ranks=np.where(layer[:,None,:]==raw[:,:,None],t,512.).min(2)
  return np.log((512.+b)/(ranks+b))*(ranks<=12)
 a=vote(prev['standard'],.75);b=vote(prev['shared'],.75)
 c=vote(prev['projection'],.75);d=vote(prev['time_conditional'],.75)
 sa=np.log((site_counts[raw]+24.)/(cover_counts[raw]+24.)).astype('f')
 prior_weight=np.log1p(site_counts[raw]+cover_counts[raw])*.14
 def votes(z):
  return np.sum((raw[:,:,None]==z[:,None,:])/(1.+np.arange(z.shape[1],dtype='f')),2)
 leader=.82*votes(prev['minimal_first'])+.61*votes(prev['empirical_first'])+.43*votes(prev['sure'])
 same=(raw[:,:,None]==raw[:,None,:]).sum(2)
 def transport(name,p):
  score=np.exp(p-p.max(1,keepdims=True))/same
  ids,quality=stable_unique(raw,score,8)
  votes0=weights['committee']
  y,z=stable_unique(np.column_stack([ids,votes0[0]]),
       np.column_stack([quality,.27*votes0[1]]),10)
  weights[name]=(y,z)
 base=.41*a+.52*b+.19*c+.21*d-.43*np.stack([a>0,b>0,c>0,d>0]).sum(0)+leader
 transport('transfer',base+.33*sa+prior_weight)
 transport('reverse',base-.33*sa+prior_weight)
 transport('plain',base+prior_weight)
 # Prefer a large difference between local and projected support in either
 # direction. A site displaced by chemistry in both is less specific.
 contrast=.34*np.abs(sa)+.16*np.abs(a-c)
 transport('specificity',base+contrast+prior_weight)
 return weights
def nominations(orders,prior,risk,history):
 n=len(orders['sure']);groups=[]
 for j in range(0,n,1024):
  cut=slice(j,j+1024)
  g=first_lists({k:orders[k][cut]for k in LEADS},{k:prior[k][cut]for k in SOURCES},risk,*history)
  groups.append(g)
 return {key:tuple(np.concatenate([a[key][j]for a in groups])for j in range(2))for key in groups[0]}
def allocate(direct,first,mask):
 i=mask.cumsum(1)-1;j=(~mask).cumsum(1)-1
 return np.where(mask,take(first,i.clip(0)),take(direct,j.clip(0)))
def interleave(direct,first,price,profile=(1.38,1.08),bonus=None):
 # A direct hit's expected contribution and a first-study hit's marginal
 # likelihood each fall with rank within the corresponding list.
 x=np.log(np.arange(1.,11.))[None]
 a=-profile[0]*x
 b=-profile[1]*x+price[:,None]
 if bonus is not None:b=b+bonus
 n=len(direct);values=np.column_stack([np.broadcast_to(a,(n,10)),b])
 ix=np.argsort(-values,axis=1,kind='stable')[:,:10]
 return allocate(direct,first,ix>=10)
def posterior(z):
 # The prior models are trained on calendar cohorts with substantially
 # different first-study prevalence. Use log odds as a relative signal.
 pos=np.clip(z['new_active'],.0005,1.)
 all_new=np.clip(z['first'],.0005,1.)
 new_only=np.clip(z['first_only'],.0005,1.)
 p=pos**.50*all_new**.25*new_only**.25
 d=np.clip(.44*z['head']+.46*z['credit']+.2*z['cost'],.01,1.)
 return np.log(p)-np.log(d)
def support(m):
 # Baseline molecular cover score from the independent direct module.
 return -1.45*np.arcsinh(np.clip(m,-2.5,4.5)/.88)
def coherence(items):
 # Score how well separated the first familiar or unfamiliar offer is
 # from the runner-up across a committee, never across other molecules.
 z=items['committee'][1]
 return np.clip(np.log((z[:,0]+.1)/(z[:,1]+.1)),0.,2.)-.52
def first_bonus(items):
 s=items['committee'][1]
 q=np.log(s.clip(.012)/s[:,:1].clip(.012))
 return .32*(q+np.log(np.arange(1.,11.))[None])

