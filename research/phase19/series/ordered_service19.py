"""Separate use of historical study context for admission and order."""
import serve_stable19
from serve_stable19 import IndependentStudy
from study_service19 import require,pin
from pathlib import Path
import numpy as np
SERVICE='2e1e62593383ca82193e6064902c354b623696543c5ed7098f51e3cac4a59be8'
STABLE='6a2891de4862519c340863f1a1f5de15a972202c78a08c6036d78bb2b65abdda'
class StudyPolicy:
 """Compatibility adapter for LiveIndependent and the upstream Joint Prediction bridge.
 Keep independent activation diagnostics for the two roles. The .delta field
 follows the downstream utility, and admission_delta excludes the signed graph.
 """
 def __init__(self,service,policy='average_ordering'):
  require(policy in ('average_ordering','average_full','average','expected'),'Unknown approach')
  require(isinstance(service,IndependentStudy),'Need the fixed-shape model')
  self.service=service
  self.model=service.model
  self.policy=policy
 def propose(self,packed,native,features,names,initial,active_logits,weak_logits,entry,utility,
             distances,clear,*,held_fold=None,protected=True):
  method='average_full' if self.policy=='average_ordering' else self.policy
  a,b,d=self.service.propose(packed,native,features,names,initial,active_logits,weak_logits,
               entry,utility,distances,clear,held_fold=held_fold,protected=protected,method=method)
  order=d['total']
  admit=d['delta'] if self.policy=='average_ordering' else order
  adjusted=entry+d['graph']+admit
  if self.policy!='average_ordering':np.testing.assert_array_equal(adjusted,a)
  np.testing.assert_array_equal(b,utility+order)
  np.testing.assert_array_equal(adjusted[~clear],entry[~clear])
  np.testing.assert_array_equal(b[~clear],utility[~clear])
  return adjusted,b,dict(d,policy=self.policy,previous_delta=d['delta'],admission_delta=admit,delta=order)
 def finish(self,*args,**kwargs):
  return self.service.finish(*args,**kwargs)
def load(root,reference,temporary,threads):
 pin(Path(serve_stable19.__file__),STABLE)
 return IndependentStudy(root,SERVICE,threads=threads,reference=reference,temporary=temporary)
