"""Optional background controls for an already evaluated Joint Prediction call.

The caller must use exactly the original prepared reference, if any.
Voter scope normalizes both enrichment steps using the actual approved
voters of each molecule. Component scope uses all representatives in its
connected component of accepted chemistry links. It is available only for
a common supplied library. The original package is never mutated.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import joint_lineage18 as lineage
import joint_context18 as context
import joint_context_vote18 as intervention
from joint_broad_identity18 import canonical
def require(x,msg):
 if not x:raise ValueError(msg)
def groups(scope,mapping,representatives,active,peers,weights,external=False):
 n=len(representatives)
 require(scope in ('component','voters'),'Background must be component or voters')
 require(not external or scope=='voters','Component background is defined only on a common query library')
 require(peers.shape==weights.shape and peers.shape[1]==12,'Peer contract')
 require(np.all((peers>=-1)&(peers<len(mapping))),'Invalid peer row')
 valid=(peers>=0)&(weights>.33)
 require(np.array_equal(active,np.flatnonzero(valid.any(1))),'Trace eligibility')
 index=np.full(len(mapping),-1,'i4');index[representatives]=np.arange(n,dtype='i4')
 pos=np.where(valid,index[peers],-1)
 require(np.array_equal(pos>=0,valid),'A peer is not a screened representative')
 i,j=np.nonzero(valid)
 if not external:require(not (mapping[i]==pos[i,j]).any(),'Self peer')
 if scope=='component':
  graph=csr_matrix((np.ones(len(i),'i1'),(mapping[i],pos[i,j])),shape=(n,n))
  _,code=connected_components(graph,directed=False)
  bucket={};who={}
  for a,v in enumerate(code):bucket.setdefault(v,[]).append(a)
  for row in active:who.setdefault(code[mapping[row]],[]).append(row)
  for k,ix in who.items():yield np.asarray(ix,'i4'),np.asarray(bucket[k],'i4')
 else:
  voters={}
  for row in active:
   key=tuple(sorted(pos[row,valid[row]].tolist()))
   require(len(key)==len(set(key))and len(key)>0,'Duplicate or empty voter set')
   voters.setdefault(key,[]).append(row)
  for key,ix in voters.items():yield np.asarray(ix,'i4'),np.asarray(key,'i4')
def refocus(service,decision,*,reference=None,scope='voters'):
 """Return another Complete.analyze tuple for delivery, including unmodified direct fields.

 The indices, weights and requested anchors come from the original service
 call. The caller must retain the original reference, without changing its content.
 """
 require(scope in ('component','voters'),'Unsupported background scope')
 require(reference is None or scope=='voters','Component background requires a common library')
 anchors,ranked,old,batch=decision
 if not ranked:return decision
 source=batch if reference is None else reference
 require(batch['review_contract']==source['review_contract']==service.version,'Incompatible version')
 active=old['index'];known=service.known
 peers=old['peers'];weight=old['weights']
 reps,mapping,_=canonical(*source['entries'][1:])
 require(len(reps)==int(old['representatives']),'Reference roster mismatch')
 changed={k:ranked[k].copy()for k in ('inside','agreement','broad_spare')}
 count=np.zeros(len(peers),'i4')
 logs={'rate':np.empty(len(active),'i4'),'corroboration':np.empty(len(active),'i4')}
 if not len(active):
  return anchors,dict(ranked,**changed),dict(old,background_scope=scope,background_count=count),batch
 lookup=service.direct.inverse
 early=np.array([[lookup[t]for t in anchors['early'][i]['order']]for i in old['positions']],'i4')
 out=np.full(len(peers),-1,'i4');out[active]=np.arange(len(active))
 exposure=np.zeros(len(active),'i4')
 for rows,keys in groups(scope,mapping,reps,active,peers,weight,reference is not None):
  used=(peers[rows]>=0)&(weight[rows]>.33)
  old_ids=np.where(used,mapping[peers[rows]],-1)
  near=np.where(used,np.searchsorted(keys,old_ids),-1).astype('i4')
  require(np.array_equal(keys[near[used]],old_ids[used]),'Peer outside local background')
  if scope=='component':
   self_id=np.searchsorted(keys,mapping[rows]).astype('i4')
   require(np.array_equal(keys[self_id],mapping[rows]),'Missing component identity')
  else:self_id=np.full(len(rows),-1,'i4')
  count[rows]=len(keys)-(self_id>=0)
  members=reps[keys];s=weight[rows]
  base=source['positions'][members]
  history=lineage.history(base[:,0],base[:,1],source['ballot'][members],source['solo'][members],known,None,control='exact')
  correct=ranked['correct'][rows];broad=ranked['broad'][rows]
  first=batch['ballot'][rows]
  v=lineage.predict(history,correct,broad,early[rows],first,batch['solo'][rows],old['confidence'][rows],
     near,s,self_id,batch=64)
  inputs=dict(correct=correct,broad=broad,first=first,exact_visible=v['visible'],
     exact_rank=v['rank'],exact_preserve=v['preserve'])
  bank=context.reduce_bank(source['views'][members],known)
  x=context.reduce_bank(batch['views'][rows],known)
  ballots,fields=context.predict(x,context.reference(bank),near,s,self_id,batch=32)
  choices=intervention.place(known,inputs,ballots,fields,np.ones(len(rows),bool))
  j=out[rows];exposure[j]+=1
  logs['rate'][j]=ballots['rate'][:,0]
  logs['corroboration'][j]=fields['rate'][:,6].astype('i4')
  for name in changed:changed[name][rows]=choices[name]
 require(np.all(exposure==1)and np.all(count[active]>0),'Coverage error')
 for key,x in changed.items():
  y=ranked[key];mask=known[y]
  require(np.array_equal(x[mask],y[mask]) and np.array_equal(mask,known[x]),'Supported position drift')
  require(np.all(np.diff(np.sort(x,axis=1),axis=1)>0),'Repeated protein')
 trace=dict(old,**logs,background_scope=scope,background_count=count)
 return anchors,dict(ranked,**changed),trace,batch

def analyze(service,batch,*,reference=None,scope='voters'):
 """Single-call variant for a fixed reference or supplied library."""
 raw=service.analyze(batch,reference=reference)
 return refocus(service,raw,reference=reference,scope=scope)

