"""Three-seed first-study transfer. Separate molecular and ascertainment logits.

The mode/epoch schedule below follows the 2022–23 development check.
This module scores one query or a batch without any population statistics
from the prediction cohort. It is also used by the delivery adapter.
"""
import torch
from torch.nn import functional as F
SEEDS=(83581,44143,16283)
SPEC={'activity':10,'align':10,'contrast':10,'graph':2,'biological':2}
def build_views(predict):
 def blend(items,w=None):
  if w is None:w=[1./len(items)]*len(items)
  return tuple(sum(a*u for a,u in zip(w,head))for head in zip(*items))
 v={k:blend([predict(k,seed)for seed in SEEDS])for k in SPEC}
 v['late']=blend([v[k]for k in ('activity','align','contrast')],[.4,.4,.2])
 v['sparse']=blend([v[k]for k in ('graph','biological')],[.5,.5])
 v['complete']=blend([v[k]for k in ('late','graph','biological')],[.65,.20,.15])
 return v
def recipes(v,c):
 for m in ('activity','graph','align','contrast','biological'):
  q,s,u=v[m]
  yield m+'_event',q
  yield m+'_active',q+F.logsigmoid(s)
  yield m+'_priority',q+F.logsigmoid(s)-.2*u+.38*c
 for m in ('late','sparse','complete'):
  q,s,u=v[m];a=q+F.logsigmoid(s)
  yield m+'_event',q
  yield m+'_active',a
  yield m+'_priority',a-.2*u+.38*c
  yield m+'_conditioned',a-.6*u+.66*c
  yield m+'_change',q-u
  yield m+'_prior',u.expand_as(q)
 yield 'closed',c[None].expand_as(q)

