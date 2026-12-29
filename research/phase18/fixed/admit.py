"""Inference-only stage-4 interface for evidence-conditioned exchange on an expanded nominee union.

All decisions are query-local. The caller always supplies the original ranking explicitly.
An absent prior winner is preserved instead of reading the first candidate as a fallback.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import log_expit,expit

def take(x,j):return np.take_along_axis(x,j,axis=1)
def best(ids,score,k=10):
 assert ids.shape==score.shape and np.all((ids>=0).sum(1)>=k)and np.all(np.isfinite(score[ids>=0]))
 return take(ids,np.argsort(-np.where(ids>=0,score,-np.inf),axis=1,kind='stable')[:,:k])
def inverse(ids,base):
 idx=np.full((len(ids),max(int(ids.max()),int(base.max()))+2),-1,'i4')
 idx[np.arange(len(ids))[:,None],ids]=np.arange(ids.shape[1])
 j=take(idx,base);present=j>=0
 assert np.array_equal(take(ids,j)[present],base[present])
 return j,present
def forest(t):
 raw=t['reported'];avg=t['balanced_reported'];v=t['confirmed'];w=t['weak'];rank=t['rank']
 a=.56*raw+.30*avg+.14*rank
 # Separate likelihood of being reported from measured preference.
 moderate=a+.30*log_expit(v).clip(-5.,0.)-.22*np.logaddexp(0.,w+2.70)
 sibling=.46*t['siblings']+.32*raw+.22*rank
 return {'triage':a,'reported':raw,'weighted':avg,'rank':rank,'selective':moderate,'siblings':sibling,
   'context_free':t['context_free'],'history_only':t['history_only']}
def network(m):
 active=m['reported'];confirm=m['confirmed'];seen=m['observed'];weak=m['weak']
 combined=.40*active+.22*(seen+log_expit(confirm))+.38*m['rank']
 joint=.32*m['siblings']+.54*combined+.14*m['joint']
 selective=combined+.27*log_expit(confirm).clip(-5.,0.)-.17*np.logaddexp(0.,weak+2.3)
 return dict(neural=combined,neural_co=joint,neural_selective=selective)
def pair_context(ids,base,graph):
 # Read each candidate's agreement with a protected, deployed prefix. No outcome flags.
 w=np.asarray([.50,.23,.16,.11],dtype='f')
 return sum(g*graph[base[:,j,None],ids]for j,g in enumerate(w))
@dataclass(frozen=True)
class Rule:
 channel:str='triage'
 protect:int=5
 maximum:int=2
 margin:float=.50
 scope:str='all'
 guard:str='none'
 joint:float=0.
 priority:str='slot'
 def apply(self,ids,src,base,scores,co=None):
  if not 1<=self.protect<=9 or not 1<=self.maximum<=10-self.protect:raise ValueError('invalid exchange budget')
  if ids.shape!=src.shape or len(ids)!=len(base)or base.shape[1]!=10:raise ValueError('candidate shape')
  if np.any(np.diff(np.sort(base,1),1)==0)or np.any(base<0):raise ValueError('original list')
  valid=(ids>=0)
  if not np.all((src>0)==valid):raise ValueError('source mask')
  loc,visible=inverse(ids,base)
  used=np.zeros_like(ids,bool);ii=np.arange(len(ids))[:,None];b,j=np.nonzero(visible)
  used[b,loc[b,j]]=True
  u=np.asarray(scores[self.channel])
  if not np.isfinite(u[valid]).all():raise ValueError('Nonfinite score')
  if self.joint:
   if co is None:raise ValueError('joint context required')
   u=u+self.joint*co
  if self.scope=='all':pool=valid
  elif self.scope=='old':pool=(src<=3)&valid
  elif self.scope=='union':pool=(src<=4)&valid
  elif self.scope=='fresh':pool=src>=4
  elif self.scope=='molecular':pool=src==3
  elif self.scope=='history':pool=src==4
  elif self.scope=='auxiliary':pool=src>=5
  else:raise ValueError(self.scope)
  winner=np.argsort(-np.where(pool&~used,u,-np.inf),axis=1,kind='stable')[:,:self.maximum]
  displayed=take(u,loc)
  at_risk=visible&(np.arange(10)>=self.protect)
  loser=np.argsort(np.where(at_risk,displayed,np.inf),axis=1,kind='stable')[:,:self.maximum]
  old=take(loc,loser)
  accept=take(pool&~used,winner)&take(at_risk,loser)&(take(u,winner)>take(u,old)+self.margin)
  def gain(tag):return take(scores[tag],winner)-take(scores[tag],old)
  if self.guard=='selective':
   accept&=(gain('reported')>-.10)&(gain('weak')<0)&(gain('confirmed')>0)
  elif self.guard=='dual':
   accept&=(gain('reported')>0)&(gain('siblings')>0)&(gain('confirmed')>-.35)
  elif self.guard=='independent':
   accept&=(gain('reported')>0)&(gain('neural')>0)&(gain('weak')<.25)
  elif self.guard=='weak':
   accept&=(gain('triage')>-.15)&(gain('weak')<-.5)
  elif self.guard!='none':raise ValueError(self.guard)
  # Preserve non-exchanged ranks. When requested, assign the highest scoring accepted challenger
  # to the earliest available position. Rejects between accepted proposals must remain rejected.
  out=base.copy()
  if self.priority=='slot':
   b,z=np.nonzero(accept)
   out[b,loser[b,z]]=ids[b,winner[b,z]]
  elif self.priority=='display':
   avail=np.sort(np.where(accept,loser,10),axis=1)
   b,z=np.nonzero(accept)
   at=accept.cumsum(1)-1
   out[b,avail[b,at[b,z]]]=ids[b,winner[b,z]]
  else:raise ValueError(self.priority)
  assert np.all(out[:,:self.protect]==base[:,:self.protect])and np.all(np.diff(np.sort(out,axis=1),axis=1)>0)
  return out
def conditions(deep=False):
 # Frozen candidates. Each intervention isolates an evidence or admission decision.
 specs=[
 ('old_triage',Rule(scope='old')),
 ('union_triage',Rule(scope='union')),
 ('all_triage',Rule()),
 ('all_recover',Rule(protect=4,maximum=3,margin=.15,priority='display')),
 ('all_weighted',Rule('weighted')),
 ('all_selective',Rule('selective',5,2,.38,guard='weak')),
 ('all_dual',Rule('triage',6,2,.25,guard='dual')),
 ('all_risk',Rule('selective',6,1,.1,guard='selective')),
 ('all_siblings',Rule('siblings',6,2,.25)),
 ('all_joint',Rule('triage',5,2,.50,joint=1.2)),
 ('all_joint_guard',Rule('selective',6,2,.22,guard='dual',joint=1.5)),
 ('history_rescue',Rule('triage',6,1,.16,scope='history')),
 ('molecular_rescue',Rule('triage',6,1,.16,scope='molecular')),
 ('new_rescue',Rule('triage',6,1,.16,scope='fresh')),
 ('auxiliary_rescue',Rule('triage',6,1,.16,scope='auxiliary')),
 ('new_joint',Rule('siblings',6,1,.16,scope='fresh',joint=1.5)),
 ('all_without_context',Rule('context_free')),
 ]
 if deep:
  specs.extend([
   ('neural_only',Rule('neural')),
   ('neural_siblings',Rule('neural_co',6,2,.38)),
   ('neural_weak',Rule('neural_selective',5,2,.32,guard='weak')),
   ('two_model',Rule('mixed',5,2,.5)),
   ('two_model_strict',Rule('mixed_selective',6,2,.28,guard='independent')),
   ('two_model_joint',Rule('mixed_co',6,2,.22,guard='independent',joint=1.25)),
   ('two_model_rescue',Rule('mixed',6,2,.12,scope='fresh',guard='independent')),
  ])
 return dict(specs)
def record(query_id,uniprot,axis_id,index,scorer,scores,eligible=True,*,direct=None,donor=None,support=None,sequence=None,embedding=None,donor_axis=None,links=None):
 """Logical v1 candidate interface. Null means unavailable, zero means a measured absence."""
 direct=direct if direct is not None else (None,None);donor=donor if donor is not None else (None,None)
 support=support if support is not None else (None,None,None)
 if index is None and ('protein_conditioned'not in scores or not(sequence or embedding or links)):raise ValueError('off-axis evidence')
 if links and not donor_axis:raise ValueError('missing donor axis')
 if any(not isinstance(s,str)or not s.strip()for s in [query_id,uniprot,axis_id,scorer,*scores])or not scores:raise ValueError('empty identity')
 if index is not None and (not isinstance(index,(int,np.integer)) or index<0):raise ValueError('invalid protein index')
 if any(v is not None and(not isinstance(v,(int,np.integer))or v<0)for v in support):raise ValueError('invalid count')
 if not all(np.isfinite(x)for x in [*scores.values(),*direct,*donor]if x is not None)or any(v is None for v in scores.values()):raise ValueError('nonfinite score')
 as_float=lambda x:float(x)if x is not None else None
 return dict(version=1,query_id=query_id,uniprot=uniprot,axis_id=axis_id,protein_index=int(index)if index is not None else None,scorer_id=scorer,eligible=bool(eligible),
  scores={k:float(v)for k,v in scores.items()},ligand_evidence=dict(direct_active=as_float(direct[0]),direct_weak=as_float(direct[1]),donor_active=as_float(donor[0]),donor_weak=as_float(donor[1])),
  support=dict(zip(('active_ligands','weak_ligands','donor_count'),[int(x)if x is not None else None for x in support])),
  protein_features=dict(sequence=sequence,embedding=embedding,donor_axis=donor_axis,links=links or {}))
