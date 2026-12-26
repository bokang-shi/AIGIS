"""Local receipt verification and optional unsupported discovery assessment."""
from partner_input18 import *
from partner_service18 import PartnerBank,digest
from staged_inputs18 import build
from score18 import _pair_rank,_query_metrics
from score18 import _save as tsv
import argparse

INVENTORY='6dfbcc48e5c3c5bd165d616d68320c62f72846aed71308308b98a7efd7e6d89e'
def source(name):
 assert name in SOURCES
 folder=OUT/name;card=folder/'ready.json'
 sig=sm.sha(card);meta=sm.load(card)
 assert meta['input_code']==sm.sha(H/'partner_input18.py') and meta['fit_code']==sm.sha(H/'partner_fit18.py')
 for k,h in meta['files'].items():assert sm.sha(folder/k)==h
 obj=PartnerBank(folder,sig,SOURCES[name])
 base=R/'ops/workstationWide1.json'
 assert sm.sha(base)==INVENTORY
 index=sm.load(base)
 def authorized(rel,keys):
  f=R/rel;v=index['workstation/'+rel]
  assert f.stat().st_size==v['bytes'] and sm.sha(f)==v['sha256']
  return sm.read(f,*keys),v['sha256']
 chem,lookup=authorized(f'publication/results/admission/chem_{name}.npz',('ids','features','fit','panel','axis','source','keys','bank'))
 slate,receipt=authorized(f'registry/geometry/delivery/slates/{name}.npz',('ids','slot','query_origin','source_sha','fit_sha256','axis_sha256','preserve','fold'))
 assert str(chem['fit']) and str(chem['axis'])==str(slate['axis_sha256'])==sm.AXIS
 assert str(chem['panel'])==str(chem['bank'])==name
 assert str(slate['fit_sha256'])==SOURCES[name]
 assert str(chem['source'])==str(slate['source_sha'])
 assert len(chem['features'])==len(slate['ids'])
 assert list(chem['keys'])==['mass','smooth','specific','hits','fraction','specific_fraction','smooth_fraction','activity_rate','endpoint',
   'quantified','relative_potency','support','degree','maximum','focus','concentration','high_reliability','observed_fraction']
 assert not obj.direct[slate['ids']].any()
 proof=dict(arm=name,partner=sig,inventory=INVENTORY,chem=lookup,receiver=receipt,bank=SOURCES[name],axis=sm.AXIS,
    source=str(chem['source']),fit=str(chem['fit']),library=sm.sha(H/'partner_service18.py'),input_reader=sm.sha(H/'partner_read18.py'))
 return obj,chem['ids'],chem['features'],slate,proof

def verify(name,bank,slate,delivery):
 s=build(name)
 assert delivery['arm']==s.name and delivery['source']==s.source and delivery['fit']==s.details['fit_sha']
 sm.same(s.direct,bank.direct)
 sm.same(s.back,slate['query_origin']);sm.same(s.fold,slate['fold'])
 return s
def diagnostic(s,order,ref,name,method):
 mask=s.scopes['held_only']
 q=s.q[mask];t=s.t[mask];y=s.y[mask]
 assert not s.direct[order].any() and np.all(np.diff(np.sort(order,axis=1),axis=1)>0)
 where=_pair_rank(order,q,t)
 k=_query_metrics(s.n,q,y,where);valid=k['active']>0
 line=dict(arm=name,method=method,N=len(order),positive=int(valid.sum()),A=int(y.sum()),W=int((y==0).sum()),
     AP10=float(k['map10_all'][valid].mean()),hits1=int(k['hit1'][valid].sum()))
 for budget in (10,32,64,128,160,256):
  if budget>order.shape[1]:continue
  hit=(where>0)&(where<=budget)
  active=(y==1)&hit
  line.update({str(budget)+'_'+k:v for k,v in dict(actives=int(active.sum()),weak=int((hit&(y==0)).sum()),
     targets=len(np.unique(t[active])),outside12=int((active&~((ref>0)&(ref<=12))).sum()),
     outside160=int((active&(ref==0)).sum())).items()})
 return line

def first(name):
 obj,ids,v,slate,receipt=source(name)
 ix=obj.first(ids,v)
 s=verify(name,obj,slate,receipt)
 mask=s.scopes['held_only']
 ref=_pair_rank(slate['ids'],s.q[mask],s.t[mask])
 lines=[diagnostic(s,slate['ids'],ref,name,'receiver')]
 for k in obj.names:
  lines.append(diagnostic(s,obj.ids[k][ix],ref,name,k))
 path=OUT/name/'single.tsv'
 tsv(path,lines)
 for row in sorted(lines,key=lambda row:-row['AP10']):
  print(row['method'],'%.5f'%row['AP10'],*[row[k]for k in ('hits1','10_actives','10_weak','10_targets','10_outside12','10_outside160','160_actives','160_outside160')])
 sm.dump(path.with_suffix('.json'),dict(inputs=receipt,scores=sm.sha(path),ids=sm.stamp(ix)))

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('name',choices=tuple(SOURCES));args=parser.parse_args();first(args.name)
