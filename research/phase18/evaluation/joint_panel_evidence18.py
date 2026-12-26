"""Prediction-only historical and live features over a library of direct nominations.

No study, release date, receptor ID, cohort, assay, document, validity flag,
observed frequency in the assessment set or label is a feature. IDs serve only
to match nominations. The role of an independent candidate is fixed upstream.
"""
import numpy as np
N=20429
SIZE=112
DEPTH=12
MIN=.33
LABELS=tuple(k+'_'+str(e)+'_'+u for k in ('coupled','aligned','tail')for e in (6,15)
             for u in ('logobs','sign','strength'))+('teacher_count',)
def gather(v,i):return np.take_along_axis(v,i,axis=1)
def ranks(x):
 # Preserve the original order for ties inside a ballot.
 return np.argsort(np.argsort(-x,axis=1,kind='stable'),axis=1,kind='stable').astype('f')+1
def posterior(a,b,s):
 return a-np.logaddexp(0.,-b-.14*s)
def local(ids,x):
 t=np.asarray(ids)
 if t.ndim!=2 or t.shape[1]!=SIZE or t.dtype.kind not in 'iu' or t.min()<0 or t.max()>=N:
  raise ValueError('Expected n x 112 direct proposals in reviewed order')
 if (np.diff(np.sort(t,axis=1),axis=1)<=0).any():raise ValueError('Repeated target in direct proposals')
 v=np.asarray(x,'f')
 if v.shape!=(*t.shape,19)or not np.isfinite(v).all():raise ValueError('Expected finite n x 112 x 19 offer fields')
 n=len(t);a,b,c=(v[:,:,j:18:3]for j in range(3));count=v[:,:,18]
 A=a.mean(2);B=b.mean(2);C=c.mean(2)
 vote=posterior(a,b,c);V=vote.mean(2)
 mass=np.exp((V-V.max(1,keepdims=True)).clip(-40.,0.))
 prob=mass/mass.sum(1,keepdims=True)
 alternate=V-.45*count
 exposure=prob**.6
 ballots=ranks(vote)
 ans={}
 def add(name,w):
  assert name not in ans
  ans[name]=np.broadcast_to(w,t.shape).astype('f',copy=False)
 ix=np.arange(1,SIZE+1)[None,:]
 add('primary',ix<=64);add('slot',np.where(ix<=64,ix,ix-64))
 add('support',count)
 for family,k in enumerate(('coupled','aligned','tail')):
  loc=slice(2*family,2*family+2)
  for tag,m in (('exposure',a),('sign',b),('intensity',c)):
   add(k+'_'+tag,m[:,:,loc].mean(2))
  add(k+'_votes',np.log1p(ballots[:,:,loc].min(2)))
 add('credit_top3',(ballots<=3).sum(2));add('credit_top10',(ballots<=10).sum(2))
 add('sign_disagree',b.std(2));add('credit_disagree',vote.std(2))
 add('exposure',A);add('sign',B);add('strength',C);add('credit',V)
 add('visibility_rank',np.log(ranks(A)))
 add('prior_rank',np.log(ranks(alternate)))
 rank=ranks(V);rr=rank**(-.64)
 add('relative_credit',V-V.max(1,keepdims=True));add('relative_visibility',A-A.max(1,keepdims=True))
 add('predicted_credit',prob);add('vote_rank',rr)
 add('selectivity_shift',B-(prob*B).sum(1,keepdims=True))
 add('entropy',-(prob*np.log(prob+1.e-12)).sum(1,keepdims=True))
 add('concentration',prob.max(1,keepdims=True))
 add('serendipity',V-count*.60)
 add('signed_share',1/(1+np.exp((-B).clip(-20,20))))
 add('route_count',np.minimum((a>=a.max(1,keepdims=True)-1.5).sum(2),6))
 own=np.stack(list(ans.values()),2)
 # Compact neighbour data for evidence accumulation. Primary rank is a
 # second, chemically grounded ballot distinct from the neural posterior.
 primary=np.where(ix<=64,ix**(-.61),0.)
 packet=np.stack([A,B,C,prob,rr,(rank<=3),np.broadcast_to(primary,t.shape),
     (ballots<=3).mean(2),ranks(alternate)**(-.64),exposure],2).astype('f')
 return tuple(ans),own,packet
def prepare(ids,features,batch=512):
 ids=np.asarray(ids)
 if not len(ids):raise ValueError('Empty direct slate')
 local_parts=[];peer_parts=[]
 for start in range(0,len(ids),batch):
  jj=slice(start,start+batch)
  schema,a,b=local(ids[jj],features[jj])
  local_parts.append(a.astype('f2'));peer_parts.append(b.astype('f2'))
 # Sorted integer keys map a candidate to the offer made by any neighbour.
 packed=np.asarray(ids,'i4')+np.arange(len(ids),dtype='i4')[:,None]*N
 if len(ids)*N>=2**31:packed=np.asarray(ids,'i8')+np.arange(len(ids),dtype='i8')[:,None]*N
 perm=np.argsort(ids,axis=1,kind='stable')
 index=(np.arange(len(ids),dtype='i4')[:,None]*SIZE+perm).ravel().astype('i4')
 return dict(ids=ids,local=np.concatenate(local_parts),peer=np.concatenate(peer_parts).reshape(-1,10),
     sorted=packed.ravel()[index],idx=index,columns=schema)
def graph_fields(ids,own,columns,peer_bank,peers,sim):
 z=peer_bank;original=own.astype('f')
 n=len(ids)
 if peers.shape!=sim.shape or peers.shape!=(n,DEPTH)or (peers< -1).any()or (peers>=len(z['ids'])).any():
  raise ValueError('Expected n by 12 integer neighbour indices with -1 for padding')
 if not np.isfinite(sim).all():raise ValueError('Missing chemical similarity')
 use=(peers>=0)&(sim>MIN)
 v=np.where(use,sim,0.).astype('f')
 wt=(np.maximum(v-MIN,0.)/.32)**2
 total=wt.sum(1,keepdims=True)
 wn=wt/np.maximum(total,1.e-6)
 eff=total**2/np.maximum((wt*wt).sum(1,keepdims=True),1e-9)
 height=np.minimum(1.,np.sqrt(total/1.8))
 linear=z['sorted']
 qids=np.where(use,peers,0).astype(linear.dtype)
 key=qids[:,:,None]*N+ids[:,None,:]
 dst=np.searchsorted(linear,key.ravel()).clip(max=len(linear)-1).reshape(key.shape)
 visible=(linear[dst]==key)&use[:,:,None]
 subset=z['peer'][z['idx'][dst]].astype('f')
 w=wn[:,:,None]*visible
 def vote(x):return (w*x).sum(1)
 mass=w.sum(1)
 A,B,C,prob,rr,top3,chemical,heads,rare,weight=[subset[:,:,:,j]for j in range(10)]
 yes=visible&(top3>0)
 select=vote(B)/np.maximum(mass,.001)
 vote_rank=vote(rr)
 mask=(wn.cumsum(1)-wn<.48)[:,:,None]
 near=(w*mask*rr).sum(1)/np.maximum((wn[:,:,None]*mask).sum(1),.02)
 away=(w*~mask*rr).sum(1)/np.maximum((wn[:,:,None]*~mask).sum(1),.02)
 by={k:original[:,:,j]for j,k in enumerate(columns)}
 out={}
 def add(name,val):out['peer_'+name]=np.broadcast_to(val,ids.shape).astype('f',copy=False)
 add('available',use.sum(1,keepdims=True));add('maximum',v.max(1,keepdims=True))
 add('effective',eff);add('trust',height);add('fraction',mass);add('appears',visible.sum(1))
 add('credit',vote(prob));add('credit_root',vote(weight));add('top3',vote(top3));add('head_count',yes.sum(1))
 add('rank',vote_rank);add('rank_peak',(rr*visible).max(1));add('rare',vote(rare))
 add('exposure',vote(A)/np.maximum(mass,.001));add('head_vote',vote(heads));add('primary',vote(chemical))
 add('sign',select);add('strength',vote(C)/np.maximum(mass,.001))
 add('sign_concordance',vote(B*rr));add('sign_scatter',vote(B*B)/np.maximum(mass,.001)-select**2)
 add('centre',near);add('rim',away);add('contrast',near-away)
 add('chemical_series',(v[:,:,None]*yes).max(1))
 add('overlap',vote((rr>.16).astype('f')));add('surprise',vote_rank-by['vote_rank'])
 add('relative',vote_rank-vote_rank.max(1,keepdims=True))
 add('local_rank',np.log(ranks(vote_rank)));add('series_size',(vote_rank>.20).sum(1,keepdims=True))
 add('matched',vote_rank*np.exp(-.35*by['support']))
 add('signed_margin',height*(by['sign']-select))
 add('coherence',np.sqrt(np.maximum(0.,vote_rank*by['vote_rank'])))
 sums=(vote_rank*by['vote_rank']).sum(1,keepdims=True)
 add('other_agreement',sums-vote_rank*by['vote_rank'])
 fields=np.stack(list(out.values()),2)
 if not np.isfinite(fields).all():raise ValueError('Non-finite neighbour features')
 return tuple(columns)+tuple(out),np.concatenate([original,fields],2)
def assemble(bank,index,peers,similarity,reference=None):
 donor=bank if reference is None else reference
 return graph_fields(bank['ids'][index],bank['local'][index],bank['columns'],donor,peers,similarity)
def choose(columns,v,max_width=24):
 # A common feature-blind class budget. Preserve independent top ranks,
 # rare proposals, and peer-supported alternatives. No target is inserted
 # on the strength of a training measurement.
 def col(name):return v[:,:,columns.index(name)]
 source=np.arange(1,SIZE+1,dtype='f')[None,:]
 source=np.where(source<=64,1/source,0.)
 strength=np.maximum.reduce([col('vote_rank'),np.exp(-.62*col('prior_rank')),
     col('peer_rank')**.62,col('peer_primary'),np.broadcast_to(source**.55,col('peer_rank').shape)])
 return np.argsort(-strength,axis=1,kind='stable')[:,:max_width]
