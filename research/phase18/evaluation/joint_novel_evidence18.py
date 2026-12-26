"""Contrast historical first-study nominations in an unlabelled molecular library.

The only live inputs are frozen ordered hypotheses and a chemistry-only graph.
A protein accession or report identifier is never a predictive feature. Labels
and post-screen memberships stay outside the service. New hypotheses can enter
from either the query itself or its analogues. All ranking inputs are drawn
from the caller's current library or an explicitly separate earlier reference.
"""
from pathlib import Path
import hashlib
import numpy as np
AXIS_SIZE=20429
CHANNEL=('align_event','complete_change','graph_priority','late_event','biological_event','contrast_event')
DEPTH=184
SHORT=160
MIN=.33
V=1./np.arange(1.,DEPTH+1,dtype='f')**.62
R=np.r_[np.float32(0.),V].astype('f')
def checked(rows):
 a=np.asarray(rows)
 if a.dtype.kind not in 'iu'or a.ndim!=3 or a.shape[1:]!=(len(CHANNEL),DEPTH)or not len(a):
  raise ValueError('Expected grouped n by 6 by 184 first-study nominations')
 for p in range(0,len(a),2048):
  y=a[p:p+2048]
  if y.min()<0 or y.max()>=AXIS_SIZE or (np.diff(np.sort(y,axis=-1),axis=-1)<=0).any():
   raise ValueError('Expected distinct reviewed IDs within each nomination view')
 return a
def background(rows,representatives):
 # A broad evidence contrast and its Laplace-smoothed null. No response,
 # source identifier or protein-specific training label enters these fields.
 selected=np.asarray(representatives)
 if selected.ndim!=1 or selected.dtype.kind not in 'iu'or not len(selected)or len(np.unique(selected))!=len(selected):
  raise ValueError('Expected unique eligible voting representatives')
 if selected.min()<0 or selected.max()>=len(rows):raise ValueError('Voter out of bounds')
 n=len(selected);k=len(CHANNEL)
 count=np.zeros((k,AXIS_SIZE),'f8');head=count.copy();observed=count.copy();square=count.copy()
 for start in range(0,n,1024):
  part=rows[selected[start:start+1024]];values=np.broadcast_to(V,(len(part),DEPTH)).ravel()
  for i in range(k):
   x=part[:,i]
   count[i]+=np.bincount(x.ravel(),minlength=AXIS_SIZE)
   head[i]+=np.bincount(x[:,:12].ravel(),minlength=AXIS_SIZE)
   observed[i]+=np.bincount(x.ravel(),weights=values,minlength=AXIS_SIZE)
   square[i]+=np.bincount(x.ravel(),weights=values*values,minlength=AXIS_SIZE)
 return tuple(np.asarray(z,'f')for z in ((count+1)/(n+2),(head+1)/(n+2),(observed+.4)/(n+2),(square+.25)/(n+2)))
def votes(links,scores):
 ok=(links>=0)&(scores>MIN)
 s=np.where(ok,scores,0.)
 w=(np.maximum(s-MIN,0.)/.32)**2
 total=w.sum(1,keepdims=True)
 eff=(total**2)/np.maximum((w*w).sum(1,keepdims=True),1e-8)
 power=np.minimum(1.,np.sqrt(total/1.8))
 return ok,w/np.maximum(total,.000001),power,eff
def ballot(own,context,peers,weight,profile):
 # Retain a discovery route for proposals seen across many chemistry
 # neighbours. Guarantee the first 12 per channel even without any peers.
 n=len(own);g=np.arange(n)[:,None];rule=np.arange(1,DEPTH+1)
 mass=np.zeros((n,AXIS_SIZE),'f')
 observed=profile[2]
 for j in range(len(CHANNEL)):
  who=own[:,j]
  prior=observed[j]
  v=V[None,:]*(.65+.35/((prior[who]+.02)**.45))
  mass[g,who]+=v+8.*(rule[None,:]<=12)
  others=context[peers.clip(0),j,:18]
  w=weight[:,:,None]*V[None,None,:18]*(.4+.26/((prior[others]+.02)**.5))
  # Multiple molecules may nominate the same target.
  np.add.at(mass,(g[:,:,None],others),w)
  if not np.isfinite(mass).all():raise ValueError('Non-finite nomination mass')
 order=np.argsort(-mass,axis=1,kind='stable')[:,:SHORT].astype('i4')
 if (np.take_along_axis(mass,order,axis=1)<=0).any():raise ValueError('Insufficient distinct proposals')
 return order
def surface(own,context,peers,similarity,profile,top=None):
 n=len(own)
 if peers.shape!=(n,12)or peers.shape!=similarity.shape:raise ValueError('Expected twelve chemistry neighbours')
 if peers.min()< -1 or peers.max()>=len(context)or not np.isfinite(similarity).all():raise ValueError('Invalid graph')
 ok,w,power,eff=votes(peers,similarity)
 if top is None:top=ballot(own,context,peers,w,profile)
 expected,common,observed,square=profile
 jj,ix=np.unique(np.where(ok,peers,0),return_inverse=True)
 ix=ix.reshape(peers.shape)
 references=context[jj]
 inverse=np.zeros((n+len(jj),AXIS_SIZE),'u1')
 idx=np.arange(n+len(jj))[:,None]
 q=np.arange(n)[:,None]
 heights=np.arange(1,DEPTH+1,dtype='u1')[None,:]
 own_v=[];prior_v=[];global_v=[];local_v=[]
 heads=[];small=[];hits=[];own_bits={};observed_bits={};joint_bits={};raw=[]
 close=(w.cumsum(1)-w<.54)[:,:,None]
 near=close*w[:,:,None];away=~close*w[:,:,None]
 for j,k in enumerate(CHANNEL):
  inverse.fill(0)
  inverse[idx,np.concatenate((own[:,j],references[:,j]))]=heights
  rank=inverse[q,top]
  r=R[rank]
  rank_near=inverse[n+ix[:,:,None],top[:,None,:]]
  a=R[rank_near]
  vote=(a*w[:,:,None]).sum(1)
  mu=observed[j][top]
  var=np.maximum(.002,square[j][top]-mu**2)
  own_bits['own_'+k]=r
  observed_bits['background_'+k]=np.log(mu+.004)
  observed_bits['lift_'+k]=np.log((r+.01)/(mu+.01))
  joint_bits['vote_'+k]=vote
  joint_bits['specific_'+k]=(vote-mu)/np.sqrt(var)
  joint_bits['centre_'+k]=(near*a).sum(1)/near.sum(1).clip(.04)-(away*a).sum(1)/away.sum(1).clip(.04)
  own_v.append(r);prior_v.append(mu)
  global_v.append(expected[j][top])
  local_v.append(vote)
  heads.append((w[:,:,None]*(rank_near==1)).sum(1))
  small.append((w[:,:,None]*(rank_near>0)*(rank_near<=12)).sum(1))
  hits.append((w[:,:,None]*(rank_near>0)).sum(1))
  raw.append((rank_near>0)&(rank_near<=12)&ok[:,:,None])
 def stack(x):return np.stack(x,axis=2)
 h,g,q0,b=map(stack,(own_v,local_v,prior_v,global_v))
 crown=stack(heads)
 def statistics(m,label,d):
  d[label+'_average']=m.mean(2)
  d[label+'_maximum']=m.max(2)
  d[label+'_top_two']=np.partition(m,-2,axis=2)[:,:,-2]
  d[label+'_visible']=(m>.0).sum(2)
  d[label+'_upper']=(m>=V[11]).sum(2)
  d[label+'_near_top']=(m>=V[2]).sum(2)
  d[label+'_margin']=m.max(2)-m.mean(2)
  d[label+'_tightness']=m.std(2)
  d[label+'_gap']=m.mean(2)-m.mean(2).max(1,keepdims=True)
 statistics(h,'self',own_bits)
 statistics(g,'peers',joint_bits)
 observed_bits['background_average']=q0.mean(2)
 observed_bits['background_tails']=b.mean(2)
 observed_bits['background_heads']=common[:,top].mean(0)
 observed_bits['specific_self']=((h-q0)/(q0+.04)**.67).mean(2)
 joint_bits['peer_coverage']=np.mean(hits,axis=0)
 joint_bits['peer_top12']=np.mean(small,axis=0)
 joint_bits['peer_first']=crown.mean(2)
 joint_bits['peer_max_first']=crown.max(2)
 joint_bits['peer_any']=np.logical_or.reduce(raw).sum(1)
 joint_bits['peer_directed']=np.sqrt((g*h).clip(0.)).mean(2)
 joint_bits['peer_shift']=(g-h).mean(2)
 joint_bits['peer_series']=((g-q0)/(q0+.04)**.67).mean(2)
 joint_bits['peer_consensus']=np.minimum(h.max(2),g.max(2))
 joint_bits['peer_multiplicity']=np.broadcast_to(eff,top.shape)
 joint_bits['peer_quality']=np.broadcast_to(power,top.shape)
 joint_bits['peer_similarity']=np.broadcast_to(np.where(ok,similarity,0.).max(1,keepdims=True),top.shape)
 simple=np.concatenate([h[:,:,0:2],h[:,:,3:4]],axis=2).mean(2)
 prior=((h-q0)/(q0+.05)**.6).mean(2)
 historical=.5*simple+.28*h.mean(2)+.22*h.max(2)
 collective=(1.-.66*power)*historical+power*(.48*g.mean(2)+.15*g.max(2)+.20*crown.mean(2))
 contrast=collective+.15*(1.-.50*power)*prior+.14*power*joint_bits['peer_series']
 components={**own_bits,**observed_bits,**joint_bits}
 features=np.stack(list(components.values()),axis=2).astype('f')
 if not np.isfinite(features).all():raise ValueError('Non-finite novelty fields')
 return top,tuple(components),features,dict(original=historical,combined=collective,distinct=contrast,
     overlap=collective+.39*power*joint_bits['peer_directed']+.1*joint_bits['peer_top12'])
def batches(own,reference,peers,similarity,representatives,batch=64):
 own=checked(own);reference=checked(reference)
 assert len(own)==len(peers)==len(similarity)
 profile=background(reference,representatives)
 for i in range(0,len(own),batch):
  z=slice(i,i+batch)
  yield i,surface(own[z],reference,peers[z],similarity[z],profile)
