"""Library enrichment of consensus, catalogue depth and member affinity.

Each nomination view is produced independently by the historical first-appearance
forecast. Use one independent ballot per distinct reference identity. There is
no label, benchmark key, source identifier, or activity estimate in this model.
"""
import numpy as np
from scipy.sparse import csr_matrix
from first_ballot18 import CHANNEL,N
from joint_panel_policy18 import need,take
SCORES=('individual','popular','rate','range','gain','impulse','spread','context','exclusive','specific')
DEPTH=12
def incidence(z,known):
 n=len(z)
 need(n>0 and z.shape==(n,6,184)and z.dtype.kind in 'iu','Expected six first-study nomination views')
 need(z.min()>=0 and z.max()<N and not known[z].any(),'Unexpected historical contact')
 need(not (np.diff(np.sort(z,axis=2),axis=2)==0).any(),'Repeated target in a view')
 # Saturate the leading ranks softly. Contributions from a broad tail are
 # required to distinguish consistent weak support from isolated top hits.
 profile=(1.+np.arange(184,dtype='f')/12.)**-.65
 priority=np.array([.225,.225,.10,.225,.125,.10],'f')
 values=np.broadcast_to(priority[None,:,None]*profile[None,None,:],z.shape)
 x=csr_matrix((values.ravel().copy(),z.ravel().astype('i4'),np.arange(0,z.size+1,1104,dtype='i4')),shape=(n,N))
 x.sum_duplicates();x.sort_indices()
 return x
def reduce_bank(ids,known,offset=1408):
 need(known.shape==(N,)and known.dtype.kind=='b','Historical active mask')
 fields=[]
 for i in range(0,len(ids),offset):
  q=ids[i:i+offset]
  fields.append(incidence(q,known))
 from scipy.sparse import vstack
 bank=vstack(fields,format='csr')
 return bank
def reference(bank,exclude=None):
 total=np.zeros((3,N),'f8')
 for left in range(0,bank.shape[0],512):
  q=bank[left:left+512].astype('f8')
  total[0]+=np.asarray(q.sum(0)).ravel()
  total[1]+=np.asarray(q.multiply(q).sum(0)).ravel()
  total[2]+=q.getnnz(0)
 frame=dict(bank=bank,total=total)
 if exclude is not None:
  need(len(exclude)==bank.shape[0],'Incompatible exclusion surface')
  # Strict experimental stress can pre-group using the disjoint graph.
  # This group identifier only restricts the available background.
  _,group=np.unique(exclude,return_inverse=True);group=group.ravel()
  count=np.bincount(group)
  sizes=(len(count),len(group))
  op=csr_matrix((np.ones(len(group),'f8'),(group,np.arange(len(group)))),shape=sizes)
  f=op@bank
  f2=op@bank.multiply(bank)
  ind=bank.copy();ind.data[:]=1.
  f3=op@ind
  frame.update(group=group,count=count,loss=(f,f2,f3))
 return frame
def background(frame,self_id):
 n=len(self_id);X=frame['bank'];total=frame['total']
 need(self_id.min()>=-1 and self_id.max()<X.shape[0],'Invalid reference mapping')
 if 'group'in frame:
  need(self_id.min()>=0,'Missing reference group')
  code=frame['group'][self_id]
  removed=[x[code].toarray()for x in frame['loss']]
  size=(X.shape[0]-frame['count'][code])[:,None]
 elif (self_id>=0).any():
  f=X[self_id.clip(0)].toarray().astype('f8')*(self_id>=0)[:,None]
  removed=(f,f*f,f>0)
  size=(X.shape[0]-(self_id>=0))[:,None]
 else:
  size=X.shape[0];removed=(0.,0.,0.)
 # A small nonzero frequency floor limits de novo singleton inflation.
 mu,second,hits=[((v-r).clip(0.)/np.maximum(size,1)).astype('f')for v,r in zip(total,removed,strict=True)]
 return mu,(second-mu*mu).clip(0.),hits
def index(x):
 # Break ties deterministically by global accession order, including at K.
 kth=np.partition(x,-DEPTH,axis=1)[:,-DEPTH,None]
 ok=x>kth;tie=x==kth
 include=ok|(tie&(tie.cumsum(1)<=(DEPTH-ok.sum(1))[:,None]))
 idx=np.nonzero(include)[1].reshape(-1,DEPTH)
 order=np.argsort(-take(x,idx),axis=1,kind='stable')
 return take(idx,order).astype('i2')
def estimate(query,state,peers,sim,self_id):
 n=query.shape[0];X=state['bank']
 need(peers.shape==sim.shape==(n,12)and self_id.shape==(n,),'Neighbour count')
 need(peers.dtype.kind in 'iu'and peers.min()>=-1 and peers.max()<X.shape[0],'Reference row')
 need(np.isfinite(sim).all()and sim.min()>=0 and sim.max()<=1.,'Similarity')
 ok=(peers>=0)&(sim>.33)
 sorted_ids=np.sort(np.where(ok,peers,-1),axis=1)
 need(not ((sorted_ids[:,1:]>=0)&(np.diff(sorted_ids,axis=1)==0)).any(),'Duplicate peer')
 i,j=np.nonzero(ok);v=peers[i,j]
 need(not (v==self_id[i]).any(),'Self peer')
 if 'group'in state:need(not (state['group'][v]==state['group'][self_id[i]]).any(),'Excluded peer')
 w=np.maximum(sim-.33,0.)**2*ok
 weight=w/np.maximum(w.sum(1)[:,None],1.e-8)
 effective=np.minimum(12.,1./np.maximum((weight**2).sum(1),1.e-8))
 confidence=np.minimum(1.,np.sqrt(w.sum(1)/.18))
 mass=(effective*confidence)[:,None].astype('f')
 W=csr_matrix((weight[i,j].astype('f'),(i,v)),shape=(n,X.shape[0]))
 # Assemble rank-independent recurrence without duplicating the full gallery.
 seen=X[v];seen.data[:]=1.
 freq=(csr_matrix((weight[i,j],(i,np.arange(len(i)))),shape=(n,len(i)))@seen).toarray()
 counts=(csr_matrix((np.ones(len(i),'f'),(i,np.arange(len(i)))),shape=(n,len(i)))@seen).toarray()
 own=query.toarray()
 average=(W@X).toarray()
 mu,variance,p=background(state,self_id)
 baseline=mu.clip(.001,.995)
 pop=(mass*average+own)/(mass+1.)
 coverage=(mass*freq+(own>0))/(mass+1.)
 spread=(pop-mu).clip(0.)/np.sqrt(variance+.0045)
 ratio=np.log1p(pop/(mu+.008))
 incidence=np.log1p(coverage/(p+.025))
 # In a one-sided likelihood contrast a lack of evidence earns no credit.
 def gain(x,background):
  q=background.clip(.004,.996)
  den=mass+3.
  posterior=(x*(mass+1.)+q*2.)/den
  z=posterior.clip(.00001,.99999)
  return np.maximum(0.,np.where(z>q,z*np.log(z/q)+(1.-z)*np.log((1.-z)/(1.-q)),0.))
 lift=gain(pop,baseline)
 burst=gain(coverage,p)
 context=.45*lift+.18*burst+.37*pop
 available=(own>0)|((counts>=3)&(freq>.22))
 need(np.all(available.sum(1)>=DEPTH),'Insufficient proposals')
 # Pooled proposals may be entirely absent from the query's own views.
 values=dict(individual=own,popular=pop,rate=pop/(.04+mu)**.62,
   range=(.28*own+.72*pop)*(1.+.50*incidence),gain=lift+.20*pop,
   impulse=burst+.35*pop,spread=spread,context=context,
   exclusive=.46*ratio+.44*incidence+.10*spread,
   specific=np.sqrt(pop*own)*(.65+.38*ratio+.24*incidence))
 output={};confidence={}
 for k,x in values.items():
  y=np.where(available,x,-1.e4)
  pos=index(y)
  output[k]=pos
  a=take(x,pos[:,:2])
  t=pos[:,:1]
  confidence[k]=np.column_stack((a[:,0],a[:,0]-a[:,1],take(own,t),take(average,t),take(mu+own*0,t),take(freq,t),take(counts,t),mass))
 return output,confidence
def predict(query,state,peers,sim,self_id,batch=36):
 n=len(peers)
 need(query.shape==(n,N)and 1<=batch<=160,'Unexpected query matrix')
 orders={k:np.empty((n,DEPTH),'i2')for k in SCORES}
 quality={k:np.empty((n,8),'f')for k in SCORES}
 for a in range(0,n,batch):
  ix=slice(a,a+batch)
  y,g=estimate(query[ix],state,peers[ix],sim[ix],self_id[ix])
  for k in orders:orders[k][ix]=y[k];quality[k][ix]=g[k]
 return orders,quality
