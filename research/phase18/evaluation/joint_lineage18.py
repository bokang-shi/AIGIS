"""Unlabelled protein-family voting in a caller-supplied molecular library.

The support and transfer roles are fixed upstream. All "keep" and "tail"
orders lock every supported protein at its old position. Members of those
lists may change only in the slots allocated to unfamiliar proteins.
"""
import numpy as np
from scipy.sparse import csr_matrix,load_npz
from pathlib import Path
import hashlib
from joint_panel_policy18 import need,take
from joint_panel_lane18 import promote
N=20429
PFAM='b3c025754305ccf6571207cdbce80da0acf2eeebd5cb2b7142f5e146606e47bd'
WIDTH=10
CONTROL=('exact','family','shuffled')
CASES=('keep','tail','preserve','deep','contrast','bridge','promotion','back','blend','fill','rescue','pull','fourth','two','quota','outer','reverse','rank','expand','review','slot','prefer','enrichment','credible','combine','origin','duet','visible','recent','most','backfill','level')
def bank(path):
 path=Path(path)
 with path.open('rb')as stream:
  if hashlib.file_digest(stream,'sha256').hexdigest()!=PFAM:raise ValueError('Unexpected family source')
  stream.seek(0);z=load_npz(stream)
 need(z.shape==(N,9975)and z.nnz==36357,'Unexpected Pfam catalogue')
 return z
def normalized(pfam):
 X=pfam.astype('f').tocsr()
 idf=np.log((1.+X.shape[0])/(1.+X.getnnz(0))).astype('f')
 X.data=idf[X.indices]
 norm=np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
 X.data/=np.repeat(np.maximum(norm,.001),np.diff(X.indptr))
 X.sort_indices()
 return X
def project(X):
 count=X.getnnz(1)
 width=count.max(initial=1)
 row=np.repeat(np.arange(X.shape[0]),count)
 i=np.arange(X.nnz)-X.indptr[row]
 j=np.zeros((len(count),width),'i4')
 v=np.zeros((len(count),width),'f')
 j[row,i]=X.indices;v[row,i]=X.data
 return j,v
def shuffle(X,known,popularity,seed=2012193):
 # Preserve support, domain count, and approximate nomination prevalence.
 rng=np.random.default_rng(seed)
 indices=np.arange(len(known))
 bin_id=X.getnnz(1)+known.astype('i4')*100
 perm=indices.copy()
 for b in np.unique(bin_id):
  g=indices[bin_id==b]
  buckets=max(1,min(64,len(g)//64))
  for h in np.array_split(g[np.argsort(popularity[g],kind='stable')],buckets):
   if len(h)<2:continue
   v=rng.permutation(h)
   perm[v]=np.roll(v,1)
 need(np.array_equal(known,known[perm])and np.array_equal(bin_id,bin_id[perm]),'Shuffled roles')
 need(np.array_equal(np.sort(perm),indices),'Domain permutation')
 return X[perm].tocsr()
def signals(sure,early,ballot,solo):
 # One independent weighted vector per reference identity. A receptor can
 # receive at most one vote per molecule summed over its four rankings.
 n=len(sure);rows=(sure,early,ballot,solo)
 for x,k in zip(rows,(10,10,12,12),strict=True):
  need(x.shape==(n,k)and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<N,'Nomination shape')
  need((np.diff(np.sort(x.astype('i4'),axis=1),axis=1)>0).all(),'Duplicate nominee')
 orders=np.concatenate(rows,1)
 votes=np.concatenate([w/np.arange(1,1+x.shape[1],dtype='f')**.82
              for w,x in zip((.42,.33,.16,.09),rows,strict=True)])
 pool=csr_matrix((np.tile(votes,n),orders.ravel(),np.arange(0,orders.size+1,orders.shape[1])),shape=(n,N))
 pool.sum_duplicates();pool.sort_indices()
 return pool
def history(sure,early,ballot,solo,known,pfam,control='family',seed=2012193,*,exclude=None):
 """A caller supplies exactly one representative per reference identity."""
 known=np.asarray(known)
 need(known.shape==(N,)and known.dtype==bool,'Support vector')
 need(not known[ballot].any()and not known[solo].any(),'First-study role')
 need(control in CONTROL,'Family control')
 x=signals(sure,early,ballot,solo)
 total=np.asarray(x.astype('f8').sum(0)).ravel()
 fields=dict(known=known,pool=x,total=total,control=control)
 if exclude is not None:
  need(len(exclude)==x.shape[0],'Exclusion groups')
  _,group=np.unique(exclude,return_inverse=True);group=group.ravel()
  counts=np.bincount(group)
  A=csr_matrix((np.ones(len(group),'f8'),(group,np.arange(len(group)))),shape=(len(counts),len(group)))
  fields.update(omit=A@x,mapping=group,size=counts)
 if control=='exact':return fields
 F=normalized(pfam)
 if control=='shuffled':F=shuffle(F,known,total if exclude is None else np.zeros(len(total)),seed)
 J,V=project(F)
 background=np.asarray(F.T@total).ravel()
 fields.update(F=F,J=J,V=V,background=background,norm=(V*V).sum(1))
 return fields
def kernel(state,ids,peers,sim,self_id):
 x=state['pool'];n=len(ids);r=np.arange(n)
 need(peers.shape==sim.shape==(n,12)and peers.dtype.kind in 'iu','Reference edges')
 need(self_id.shape==(n,)and self_id.max()<x.shape[0]and self_id.min()>=-1,'Reference identity')
 valid=(peers>=0)&(sim>.33)
 need(np.isfinite(sim).all()and np.max(sim)<=1. and peers.min()>=-1 and peers.max()<x.shape[0],'Chemical graph')
 need(not ((peers==self_id[:,None])&valid).any(),'Self vote')
 order=np.sort(np.where(valid,peers,-1),axis=1)
 need(not ((np.diff(order,axis=1)==0)&(order[:,1:]>=0)).any(),'Duplicate chemical vote')
 weight=(np.where(valid,(sim-.33)/.32,0.)**2).astype('f')
 total=weight.sum(1)
 wn=weight/np.maximum(total[:,None],1e-7)
 ii,jj=np.nonzero(valid)
 W=csr_matrix((wn[ii,jj],(ii,peers[ii,jj])),shape=(n,x.shape[0]))
 y=W@x
 if 'omit'in state:
  remap=state['mapping']
  need(self_id.min()>=0 and not np.any(remap[self_id[ii]]==remap[peers[ii,jj]]),'Vote in excluded component')
  own=state['omit'][remap[self_id]]
  omitted=state['size'][remap[self_id]]
 else:
  own=x[self_id.clip(0)].multiply((self_id>=0)[:,None]).tocsr()
  omitted=(self_id>=0)
 def selected(mat):return mat.toarray()[r[:,None],ids]
 vote=selected(y);same=selected(own)
 size=np.maximum(x.shape[0]-omitted,1).astype('f')[:,None]
 prior=(state['total'][ids]-same).clip(0.)/size
 # Centre and shrink to avoid overvaluing a single rare mention.
 exact=(vote-prior)/np.sqrt(.038+prior)
 confidence=np.minimum(1.,np.sqrt(total/1.8))[:,None]
 fields=dict(vote=vote,base=prior,exact=exact,power=confidence)
 family=np.zeros_like(exact)
 if 'F'in state:
  F,J,V=state['F'],state['J'][ids],state['V'][ids]
  project_rows=lambda z:((z@F).toarray()[r[:,None,None],J]*V).sum(2)
  # Remove the entire self-target contribution. Related evidence in this
  # field requires a different receptor, even for identical domain sets.
  scale=state['norm'][ids]
  local=(project_rows(y)-vote*scale).clip(0.)
  all_rows=(state['background'][J]*V).sum(2)
  background=((all_rows-project_rows(own))/size-prior*scale).clip(0.)
  family=(local-background)/np.sqrt(.06+background)
  fields.update(related=local,background=background)
 fields['family']=family
 return fields
def recommendation(state,correct,broad,early,single,solo,quality,peers,sim,self_id,details=False):
 n=len(correct);mask=state['known'];r=np.arange(n)
 need(quality.shape==(n,5)and np.isfinite(quality).all(),'Supported calibration')
 block=(correct,broad,early,single,solo)
 for z,k in zip(block,(10,10,10,12,12),strict=True):
  need(z.shape==(n,k)and z.dtype.kind in 'iu'and z.min()>=0 and z.max()<N,'Proposal index')
  need((np.diff(np.sort(z.astype('i4'),axis=1),axis=1)>0).all(),'Duplicate target')
 need(not mask[single].any()and not mask[solo].any(),'Unexpected supported proposal')
 joined=np.concatenate(block,1).astype('i4')
 available=~np.tril(joined[:,:,None]==joined[:,None,:],-1).any(2)
 ids=take(joined,np.argsort(~available,axis=1,kind='stable'))
 valid=np.arange(ids.shape[1])[None,:]<available.sum(1)[:,None]
 valid&=~mask[ids]
 # The remaining columns are masked, even where a duplicate has high support.
 x=kernel(state,ids,peers,sim,self_id)
 on=x['power'][:,0]>0
 exact=x['exact'];kin=x['family']
 relative=x['power']*(exact+.54*kin)
 def ballot(z):
  hit=ids[:,:,None]==z[:,None,:]
  profile=1./np.arange(1,1+z.shape[1],dtype='f')**.77
  return (hit*profile[None,None]).sum(2)
 c,b,e,u,v=[ballot(z)for z in block]
 prior=.54*b+.28*e+.18*c
 new=.62*u+.38*v
 agreement=(c>0).astype('i4')+(e>0)+(u>0)+(v>0)
 consensus=.045*agreement
 value=prior+.22*new+consensus+.24*relative
 alternate=.42*prior+.62*new+consensus+.30*relative
 # New consensus can compete for an unfamiliar slot. Direct members keep
 # both identity and position, even when a neighbouring protein family wins.
 def locked(base,rank,anchor=0,original=False):
  d=mask[base];nondirect=~d;position=nondirect.cumsum(1)
  keep=nondirect&(position<=anchor)
  reserved=((ids[:,:,None]==base[:,None,:])&keep[:,None,:]).any(2)
  pool=valid&~reserved
  if original:pool&=ballot(base)>0
  take_rank=np.argsort(-np.where(pool,rank,-1.e5),axis=1,kind='stable')[:,:10]
  out=np.where(nondirect&~keep,take(take(ids,take_rank),(position-anchor-1).clip(0)),base)
  out[~on]=base[~on]
  need(np.array_equal(d,mask[out])and np.array_equal(base[d],out[d]),'Supported displacement')
  return out
 keep=locked(correct,.56*c+value)
 tail=locked(correct,alternate,1)
 protected=locked(broad,.64*b+value)
 deep=locked(broad,alternate,1)
 # One transfer-permission diagnostic without the direct position lock.
 # Compare the leading credible unfamiliar member against the strongest
 # directly supported vote, using a margin that rises with direct evidence.
 hit=np.where(valid,value,-1000.).argmax(1)
 lead=ids[r,hit]
 support=mask[ids]
 quality_direct=np.where(support,relative,-1000.).max(1)
 score=relative[r,hit]
 # If no supported nominee is present, the list is already a transfer list.
 advantage=score-np.maximum(quality_direct,0.)
 high=(quality[:,3]>0)&(quality[:,1]>1.2)&(quality[:,4]>.6)
 witness=((u[r,hit]>.15)|(b[r,hit]>.18))&(x['vote'][r,hit]>.12)
 switch=on&~high&witness&(advantage>.22)
 front=promote(keep,lead,switch)
 lifted=promote(protected,lead,switch)
 adjusted=np.where(switch[:,None],lifted,keep)
 contrast=locked(correct,.45*c+prior+.38*new+.58*relative,original=True)
 # Reserve one or two late unfamiliar positions after a consensus prefix.
 # Candidate selection is independent of all role and measurement labels.
 def reserve(base,rank,offered,*,limit=2,protect=3):
  body=locked(base,rank)
  unsupported=~mask[body]
  allow=unsupported&(unsupported.cumsum(1)>protect)
  accept=np.minimum(allow.sum(1),limit)*on
  position=allow&(allow[:,::-1].cumsum(1)[:,::-1]<=accept[:,None])
  used=((ids[:,:,None]==body[:,None,:])&~position[:,None,:]).any(2)
  nominees=valid&~used
  order=np.argsort(-np.where(nominees,offered,-1.e5),axis=1,kind='stable')
  chosen=take(ids,order)
  proposal=take(chosen,(position.cumsum(1)-1).clip(0))
  out=np.where(position,proposal,body)
  need(np.array_equal(mask[out],mask[base])and np.array_equal(base[mask[base]],out[mask[base]]),'Position drift')
  return out
 firm=.52*c+value
 hint=.78*prior+.22*c+.08*relative
 host=.76*b+.24*e+.05*c+.04*relative
 importance=1.12*u+.26*v+.08*relative
 back=reserve(correct,firm,importance)
 blend=reserve(correct,hint,importance)
 fill=reserve(correct,host,importance)
 rescue=reserve(correct,firm,u+.20*v,protect=2)
 pull=reserve(correct,firm,importance,protect=2)
 fourth=reserve(correct,firm,importance,limit=1)
 two=reserve(broad,.64*b+value,importance)
 quota=reserve(correct,firm,u,protect=3)
 outer=reserve(correct,firm,importance,protect=1)
 reverse=reserve(correct,firm,np.where(u>0,1.-u,0.))
 # A separate selection path builds an entry test for unused tail positions.
 # Admission depends on disagreement, cross-model evidence and field prevalence.
 baseline=.55*e+.80*c+.50*b
 social=baseline+.11*relative+.105*consensus
 gate=locked(correct,social)
 frequency=(x['vote']+.008)/(x['base']+.008)
 documented=np.minimum(u,v)
 credible_offer=.62*u+.21*v+.17*documented
 contextual=np.log1p(frequency)+.54*kin
 reliability=credible_offer*(1+.65*x['power']*contextual)
 cheap=credible_offer*(1.+x['power']*np.maximum(relative,0.))
 def examine(body,relevance,keep,notify=True,*,width=1):
  approved=valid&keep
  # Require an unfamiliar position and protect the winning member even
  # when its nearest neighbour nominated something else.
  uncertain=((ids[:,:,None]==body[:,None,:])&approved[:,:,None]).any(1)
  allow=~uncertain&~mask[body]&((~mask[body]).cumsum(1)>1)
  vacant=allow&(allow[:,::-1].cumsum(1)[:,::-1]<=width)&on[:,None]
  subtract=vacant.copy()
  pool=valid&~(ids[:,:,None]==body[:,None,:]).any(2)&notify
  count=np.minimum(subtract.sum(1),pool.sum(1))
  subtract&=subtract[:,::-1].cumsum(1)[:,::-1]<=count[:,None]
  incoming=take(ids,np.argsort(-np.where(pool,relevance,-1.e6),axis=1,kind='stable'))
  order=np.where(subtract,take(incoming,(subtract.cumsum(1)-1).clip(0)),body)
  need(np.array_equal(mask[order],mask[body])and np.array_equal(order[mask[body]],body[mask[body]]),'Role allocation')
  return order
 strong=((b>0)&(c>0))|((b>0)&(e>0))|((x['vote']>.14)&(frequency>1.))
 paired=(b>0)&(c>0)
 extra=(u>.0)|(v>.0)
 available=(u>.31)|(v>.35)
 rank=locked(correct,baseline+.25*x['power']*(x['vote']+.25*kin))
 expansion=examine(gate,reliability,strong,extra,width=2)
 reservation=examine(gate,importance,paired,extra,width=1)
 slot=examine(keep,importance,strong,extra,width=1)
 prefer=examine(keep,importance,paired,available,width=1)
 enrichment=examine(gate,reliability,paired,extra,width=2)
 safe=examine(gate,cheap,paired,available,width=1)
 fused=locked(correct,.72*baseline+.40*credible_offer+.10*relative+.03*consensus)
 derived=examine(correct,importance,strong,extra,width=1)
 # Test the case in which two independent views actually nominate the
 # same receptor, and a control that admits the leading first-study vote.
 lead1=(u>.99)
 lead2=(v>.99)
 verified=lead1&lead2
 renew=(~high&on)[:,None]
 duet=examine(rank,importance,np.zeros_like(valid),verified)
 visible=examine(rank,importance,np.zeros_like(valid),lead1&(b>0))
 recent=examine(rank,importance,np.zeros_like(valid),lead1&renew)
 most=examine(rank,importance,np.zeros_like(valid),lead1&((b>0)|lead2))
 backfill=examine(rank,importance,np.zeros_like(valid),lead1)
 level=examine(keep,importance,np.zeros_like(valid),verified)
 results=dict(keep=keep,tail=tail,preserve=protected,deep=deep,contrast=contrast,bridge=adjusted,promotion=front,back=back,blend=blend,fill=fill,rescue=rescue,pull=pull,fourth=fourth,two=two,quota=quota,outer=outer,reverse=reverse,rank=rank,expand=expansion,review=reservation,slot=slot,prefer=prefer,enrichment=enrichment,credible=safe,combine=fused,origin=derived,duet=duet,visible=visible,recent=recent,most=most,backfill=backfill,level=level)
 need(tuple(results)==CASES,'Strategy registry')
 for k,z in results.items():
  need(z.shape==(n,10)and(np.diff(np.sort(z,axis=1),axis=1)>0).all(),'Repeated target '+k)
 if details:return results,dict(**x,ids=ids,eligible=valid,score=value,switch=switch)
 return results
def predict(state,correct,broad,early,single,solo,quality,peers,sim,self_id,*,batch=192):
 need(1<=batch<=512,'Batch size')
 n=len(correct)
 out={k:np.empty((n,10),'i4')for k in CASES}
 for j in range(0,n,batch):
  ix=slice(j,j+batch)
  rows=recommendation(state,*(v[ix]for v in (correct,broad,early,single,solo,quality,peers,sim,self_id)))
  for k,z in rows.items():out[k][ix]=z
 return out
