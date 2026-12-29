"""Historical partner candidate lists and existing prediction controls."""
from partner_emit18 import *
from rank_depth_launch18 import admitted,committed,BLOCKED
from rank_guard_ci18 import signature,data,ledger,observations,count,level
from rank_depth_screen18 import metrics0
from rank_corroborate18 import confirm
import pandas as pd
def anchor_orders(s,sig,external=False):
 name=s.name
 z,d,proof=data(name,sig)
 sm.same(s.back,z.back);sm.same(s.direct,z.direct);sm.same(s.component,z.component)
 assert s.source==z.source
 o=ledger(s,d,proof,sm.load(H/'guard_parity.json'))
 p=confirm(d['p'],s.direct,d['ids'],d['v'],d['union'],d['scores'],o['guard_fixed'],o['guard_fixed_active'])
 receipt=sm.load(H/'corroborate_sources.json')
 record=next(v for v in receipt['panels']if v['panel']==name)
 assert all(sm.stamp(v.astype('i4'))==record['hashes'][k]for k,v in p.items())
 ctrl=dict(breadth=d['base'],corrected=p['corroborate'],teacher=d['p'])
 origin={'corroborated':sm.sha(H/'corroborate_sources.json')}
 if external:
  assert committed(name)
  w,tr=admitted(s,BLOCKED)
  for k in ctrl:sm.same(ctrl[k],w[k])
  ctrl.update({k:w[k]for k in ('depth_four','depth_protected','depth_selective')})
  origin['blocked']=tr
 return ctrl,d['union'],d['scores'],origin

def query(name,external=False):
 obj,ids,v,z,proof=source(name)
 s=verify(name,obj,z,proof)
 ix=obj.first(ids,v)
 ctrl,u,c,refs=anchor_orders(s,signature(),external)
 for k,j in ctrl.items():assert j.shape==(s.n,10) and (np.diff(np.sort(j,axis=1),axis=1)>0).all()
 receipts=OUT/name/'projection/proof.json'
 assert checksums(receipts)['inputs']==proof
 cert=dict(archive=sm.sha(receipts),source=proof,other=refs)
 return s,ctrl,dict(ids=ids,v=v,u=u,c=c,nominees=z['ids'],driver=ix),obj,cert

def extract(s,g,obj,delivery,method,cols=32,first=False):
 p=g['driver']
 if first:
  idx=obj.ids[method][p,:cols]
  logit=obj.score[method][p,:cols].astype('f')
  return idx,logit
 i,v=read(s,delivery['source'],method)
 return i[:,:cols],v[:,:cols]

