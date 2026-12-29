"""Optional supplied-library Joint Prediction with historical first-study offers.

Requires the sealed direct review and 2023-05 inference assets. Call api()
from a fresh interpreter. Supply only query IDs and standardized parents.
"""
from copy import copy
from pathlib import Path
import sys,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
REVIEW='d47457752b032231340a5520e1c70c6b5fbbcec3d7a3f64654503995c53e959d'
RUNNER='2d9a2144358c1396188da9850170a7e1ea6983d2c349dd510013fe655c043955'
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard(test,reason):
 if not test:raise ValueError(reason)
def api(bundle,direct,discovery,deposit,*,expected,threads=2):
 # The earlier six-panel breadth adapter has a different module of the
 # same name. Require the sealed 2024/25 version by content before import.
 late=HERE/'supported_review'
 if not late.exists():late=HERE
 for name,h in [('joint_supported_run18',RUNNER),('joint_supported18',REVIEW)]:
  p=late/(name+'.py')
  guard(sha(p)==h,'Wrong support release '+str(p))
  if name in sys.modules:guard(Path(sys.modules[name].__file__).resolve()==p,'Start a clean interpreter')
 sys.path.insert(0,str(late))
 from joint_supported_run18 import api as instantiate
 supported,reader,n=instantiate(Path(bundle).resolve(),Path(direct).resolve(),threads)
 sys.path.insert(0,str(HERE.parent/'engine'));sys.path.insert(0,str(HERE))
 from joint_horizon18 import IndependentOffers
 from first_ballot18 import independent
 import torch
 torch.set_num_threads(threads)
 study=IndependentOffers(deposit,expected=expected)
 school=independent(discovery,threads)
 return Complete(supported,study,school),reader,n
class Capture:
 """A per-call wrapper observes ranking inputs without changing the base model."""
 def __init__(self,original,model,reference):
  self.downstream=original;self.model=model;self.reference=reference
  self.features=[];self.projections=[];self.ids=[]
 def rank(self,fp,latent,*args,**kwargs):
  result=self.downstream.rank(fp,latent,*args,**kwargs)
  v=np.asarray(latent)
  guard(v.shape==(1,384),'Expected one projected parent')
  ids,z=self.model.chemistry(self.reference,fp,v)
  self.ids.append(ids);self.features.append(z);self.projections.append(v.astype('f2',copy=True))
  return result
class Complete:
 def __init__(self,supported,study,model):
  import joint_full_policy18 as rules
  self.rules=rules;self.direct=supported;self.study=study;self.discovery=model
  self.known=supported.known;self.acc=supported.acc
  guard(np.array_equal(self.known,self.study.known),'Chronology and direct roles disagree')
  self.reference=self.study.reference(supported.library.model.ranking.surface)
  self.version=dict(supported=supported.release,deposit=self.study.expected,
        service=sha(__file__),policy=sha(rules.__file__))
 def prepare(self,items,*,retain=False):
  from joint_broad_service18 import records,pack
  app=copy(self.direct);app.library=copy(app.library);app.library.model=copy(app.library.model)
  trace=Capture(app.library.model.ranking,self.study,self.reference)
  app.library.model.ranking=trace
  prepared=app.prepare(items,retain=retain)
  prepared['review_contract']=self.version
  guard(len(trace.ids)==len(prepared['position']),'Misaligned chemistry')
  if trace.ids:
   ids,x,m=[np.concatenate(a)for a in (trace.ids,trace.features,trace.projections)]
   v=self.study.votes(ids,x,m)
   prepared.update(self.rules.prior(v,self.discovery))
   prepared['positions']=pack(records(prepared['entries'][0],self.acc,self.known),self.known)
   if retain:prepared['molecular']=(ids,x,m)
  return prepared
 def analyze(self,batch,*,reference=None):
  prior=batch if reference is None else reference
  guard(batch.get('review_contract')==prior.get('review_contract')==self.version,'Model identity required')
  lib=self.direct.library
  sure=lib.predict_prepared(batch,reference=reference,baseline='broad_sure',strategy='dual_agree')
  early=lib.predict_prepared(batch,reference=reference,baseline='aligned_minimal_first',strategy='dual')
  anchor=dict(sure=sure,early=early)
  positions=batch['position']
  if not positions or not prior['position']:return anchor,{},{},batch
  inverse={j:t for t,j in enumerate(prior['position'])}
  lookup=self.direct.inverse
  ids=lambda rows:np.array([[lookup[x]for x in rows[i]['order']]for i in positions],'i4')
  a,b=ids(sure),ids(early)
  p=np.full((len(positions),12),-1,'i4');s=np.zeros(p.shape,'f')
  for j,i in enumerate(positions):
   guard(sure[i]['peers']==early[i]['peers'],'Different chemical references')
   for k,edge in enumerate(sure[i]['peers']):
    p[j,k]=inverse[edge['row']];s[j,k]=edge['tanimoto']
  evidence=(s>.33).any(1)
  guard(np.array_equal(evidence,[sure[i]['trust']>0 for i in positions]),'Trust consistency')
  d,h=self.rules.direct(self.direct.fit,batch['offer'],prior['offer'],p,s,self.known,a)
  rankings,trace=self.rules.allocations(self.known,a,b,batch,prior,p,s,d,h,external=reference is not None)
  trace.update(direct=d['joint'],confidence=d['joint_gate'],weights=s,peers=p,trust=evidence,positions=np.asarray(positions))
  return anchor,rankings,trace,batch
 def deliver(self,prepared,*,strategy):
  guard(strategy in self.rules.MODES,'Unrecognised prediction rule')
  anchors,decisions,trace,batch=prepared
  use='early'if strategy in self.rules.EARLY else'sure'
  answer=[dict(row)for row in anchors[use]]
  if not decisions:return answer
  active=trace['index']
  for a,j in enumerate(active):
   i=trace['positions'][j];row=answer[i];v=decisions[strategy][j]
   order=self.acc[v].tolist();previous=row['order']
   ranks=lambda values:{int(t):u+1 for u,t in enumerate(values)}
   teacher=ranks(trace['direct'][j]);vote=ranks(batch['ballot'][j]);fitted=ranks(batch['solo'][j])
   review=[]
   for rank,(t,protein)in enumerate(zip(v,order,strict=True),1):
    x=int(t);prior_rank=previous.index(protein)+1 if protein in previous else None
    evidence=dict(supported=bool(self.known[x]),initial_joint_rank=prior_rank,
      direct_proposal_rank=teacher.get(x),first_study_ballot=vote.get(x),
      first_study_fit=fitted.get(x),changed=protein!=row['independent'][rank-1],
      direct_review_changed=protein!=previous[rank-1])
    if prior_rank is not None:
     evidence['initial_joint_evidence']=row['ranked'][prior_rank-1]['evidence']
    review.append(dict(rank=rank,uniprot=protein,evidence=evidence))
   marker=dict(version=self.version,previous_strategy=row['strategy'],anchor=previous,changed=order!=previous,
     direct_head=str(self.acc[trace['direct'][j,0]]),direct_margin=float(trace['confidence'][j,1]),
     first_study_head=str(self.acc[batch['ballot'][j,0]]),prior_study_head=str(self.acc[batch['solo'][j,0]]),
     series_head=str(self.acc[trace['rate'][a]]),series_votes=int(trace['corroboration'][a]))
   row.update(order=order,ranked=review,strategy=strategy,competition_review=marker)
  for row in answer:
   guard(row['order']==[x['uniprot']for x in row['ranked']]and len(set(row['order']))==10,'Metadata drift')
   guard(row['trust']>0 or row['order']==row['independent'],'No eligible neighbours')
  return answer
 def predict_prepared(self,batch,*,reference=None,strategy):
  return self.deliver(self.analyze(batch,reference=reference),strategy=strategy)
 def predict(self,items,*,reference=None,strategy):
  context=None if reference is None else self.prepare(reference)
  return self.predict_prepared(self.prepare(items),reference=context,strategy=strategy)
