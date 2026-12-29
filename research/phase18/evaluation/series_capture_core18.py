"""Distinct-neighbour, background-adjusted nominations under fixed receptor evidence."""
import numpy as np
from scipy.sparse import csr_matrix
from types import SimpleNamespace
METHODS=('molecule','peers','leader','paired','family','shuffle','signed')
BROAD=('molecule','paired','family')
MIX=np.asarray([.26,.26,.13,.20,.15],'f')
FLOOR=-1.e4
def validate(v,msg):
 if not v:raise ValueError(msg)
def geometry(n,rows,reference,neighbours,weights,cluster):
 """The caller registers representatives and any group exclusion before use."""
 assert rows.ndim==reference.ndim==1
 assert rows.min()>=0 and rows.max()<n and reference.min()>=0 and reference.max()<n
 assert len(np.unique(reference))==len(reference)and len(np.unique(rows))==len(rows)
 assert neighbours.shape==weights.shape==(len(rows),12)and neighbours.min()>=-1 and neighbours.max()<n
 assert np.isfinite(weights).all()and weights.min()>=0 and weights.max()<1.
 allowed=(neighbours>=0)&(weights>.33)
 i,j=np.nonzero(allowed)
 hit=neighbours[i,j]
 validate(np.isin(hit,reference).all()and not (hit==rows[i]).any(),'Self or out-of-scope chemical vote')
 knn=csr_matrix((np.ones(len(i),'i1'),(i,hit)),shape=(len(rows),n))
 validate((knn.data==1).all(),'Repeated reference')
 blocked=source=position=None
 count=np.full(len(rows),len(reference),'i4')
 if cluster is None:
  validate(not np.intersect1d(rows,reference).size,'External representatives must be disjoint')
 else:
  validate(len(cluster)==n and not (cluster[rows[i]]==cluster[hit]).any(),'Cross-cluster peer')
  codes=np.unique(cluster,return_inverse=True)[1].ravel()
  freq=np.bincount(codes[reference],minlength=codes.max()+1)
  position=codes[rows];count-=freq[position]
  if freq.max()==1:
   lookup=np.full(len(freq),-1,'i4')
   lookup[codes[reference]]=reference
   source=lookup[position]
  else:
   blocked=csr_matrix((np.ones(len(reference),'i4'),(codes[reference],reference)),shape=(len(freq),n))
 members=np.diff(knn.indptr)
 validate((count>=members).all()and count.min()>0,'Insufficient eligible background')
 return SimpleNamespace(n=n,rows=rows,reference=reference,members=members,knn=knn,source=source,
   blocked=blocked,position=position,count=count)
def log_table():
 a,b=np.indices((13,13))
 good=(b>=2)&(b<=a)
 p=np.divide(b,a,out=np.ones_like(b,'f8'),where=good)
 return b*np.log(p)+(a-b)*np.log((1.-p).clip(1.e-16))
TERM=log_table()
def lift(k,m,background,total):
 """Jeffreys-smoothed frequency comparison, used only as an ordering score."""
 p=(background+.5)/(total+1.)
 v=TERM[m,k]-k*np.log(p)-(m-k)*np.log1p(-p)
 return np.where((k>=2)&(k>m*p),np.sqrt(2.*v.clip(0.)),0.).astype('f')
def raw(data,prior,stats,active):
 # Values are aligned to one ascending block of unfamiliar receptor indices.
 n,c,t=data.shape;assert c==8 and prior.shape==(5,t)
 x=data.astype('f')
 l=np.einsum('k,nkt->nt',MIX,x[:,:5]+prior[None])
 l=(l-stats['prior_mean'][:,None])/(.25+stats['prior_sd'][:,None])
 z=(x[:,:5]-stats['center'][:,:5,None])/(.25+stats['scale'][:,:5,None])
 local=.5*(l.clip(-5.,5.)+z.max(1).clip(-5.,5.))
 sign=-np.logaddexp(0.,-x[:,5]).clip(0.,6.)
 x[:,6:,~active]=-np.inf
 # Distinct budgets contribute the larger deviation in the same channel.
 both=x[:,:,None,:]>stats['cut'][:,:,:,None]
 return local,sign,both.reshape(n,2*c*t)
def background(events,heads):
 result=np.zeros(events.shape[1],'i4')
 reference=heads.reference
 for i in range(0,len(reference),4096):result+=events[reference[i:i+4096]].sum(0,dtype='i4')
 removal=None
 if heads.blocked is not None:removal=(heads.blocked@csr_matrix(events,dtype='i4')).toarray()
 return result,removal
def transfer(events,graph,total,removal):
 n=len(graph.rows);width=events.shape[1]
 # CSR counts avoid repeated expansion of every subject into twelve copies.
 # All clips operate on counts, never labels.
 scores=np.zeros((n,width),'f')
 for left in range(0,n,4096):
  stop=min(left+4096,n)
  pairs=graph.knn[left:stop]@events.view('i1')
  i,j=np.nonzero(pairs>=2)
  if not len(i):continue
  k=pairs[i,j].astype('i4');i+=left
  base=total[j]
  if graph.blocked is not None:base=base-removal[graph.position[i],j]
  elif graph.source is not None:
   src=graph.source[i];base=base-((src>=0)&events[src,j])
  den=graph.count[i]
  validate((base>=k).all()and (base<=den).all(),'Corrupt background')
  scores[i,j]=lift(k,graph.members[i],base,den)
 return scores.reshape(n,8,2,width//16).max(2)
def predictions(focal,status,s):
 """Produce untruncated per-receptor scores. FLOOR marks no nominated identity."""
 one=s[:,0];two=np.zeros_like(one)
 for i in range(1,5):
  x=s[:,i]
  two=np.maximum(two,np.minimum(one,x));one=np.maximum(one,x)
 both=.5*(one+two)
 def adjusted(x):
  return np.where(x>0.,x+.5*focal,FLOOR)
 return dict(molecule=focal,peers=np.where(both>0.,both,FLOOR),leader=adjusted(one),paired=adjusted(both),
   family=adjusted(.5*(one+np.maximum(two,s[:,6]))),shuffle=adjusted(.5*(one+np.maximum(two,s[:,7]))),
   signed=np.where(both>0.,both+.5*(focal+s[:,5]+status),FLOOR))

