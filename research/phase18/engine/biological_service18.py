"""Additional experimental admission sources for a copy of the screened receiver.

The reference model and archived software bundle stay intact. This module
only adds decisions after fitting. Never use on controlled receptor/family
or pre-2024 tasks. A query alias falls back to the non-structural route.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from proteome_service18 import (aggregate,values,known_bank,predict_models,union_scores,
  admission_probability,PREFIX,decide,POLICY,merge_streams,switch,sha,BASE)
from contact_service18 import Contact,keys,exact
from atlas_policy18 import rule
ROOT=Path(__file__).resolve().parents[1]
for path in (ROOT/'evaluation',ROOT/'registry/geometry/contact23'):
 sys.path.insert(0,str(path))
from spatial_cpu import Spatial,PACK_SHA,_top,VERSIONS,rdBase
from projection_cpu import Projected,PROJECTION_SHA
from spatial_gate import gate,mass
from fusion23 import first
def allocate(options,known,direct,closest,atlas,spatial,projection=None):
 chem=options['chemical_combined'];mix=options['switch_breadth']
 out={}
 for method in ('distinct','conservative'):
  z,_,decisions=rule(chem,mix,known,closest,atlas,method)
  out[method]=z
 for kind,x in gate(out['distinct'],known,direct,spatial['unsupported_ids'],spatial['ids'],atlas['unsupported'],chem):
  out['main_'+kind]=x
 if projection is not None:
  # Probe agreement in a second, likelihood-corrected protein representation.
  # Preserve novelty of recommendations while never keying on protein identity.
  a=out['main_confirmed'];b=projection['unsupported_ids'];b0=projection['ids']
  valid=(b[:,:5,None]==b0[:,None,:10]).any(2)
  agree=(b[:,:5,None]==spatial['unsupported_ids'][:,None,:12]).any(2)
  for name,ok in [('project',valid),('consensus',valid&agree)]:
   allowed=(direct<.15)[:,None]&ok
   additions=np.where(allowed,b[:,:5],-1)
   out[name]=first(np.column_stack([a[:,:1],additions[:,:1],a[:,1:4],additions[:,1:3],a[:,4:7],additions[:,3:5],a]))
 return out
def ranked(z,support,k=12):
 ids=_top(z,k);u=_top(np.where(support[None],-np.inf,z),k)
 return dict(ids=ids,scores=np.take_along_axis(z,ids,1),unsupported_ids=u,unsupported_scores=np.take_along_axis(z,u,1))
class Sources:
 def __init__(self,base,*,folder,contact=BASE/'biology/contact.npz',role=None,projection=True,strict_versions=False,history_file=None):
  from paths18 import R,LOCAL,A
  if base.policy!='switch_breadth':raise ValueError('The calibrated breadth route is required')
  bank=base.model;self.known=bank.group==2
  self.contact=Contact(contact,bank.axis,self.known)
  self.spatial=Spatial(Path(folder)/'spatial/portable/sitepack.npz',strict_versions=strict_versions)
  if rdBase.rdkitVersion!=VERSIONS['rdkit']:raise ValueError('Incorrect RDKit version')
  if not np.array_equal(bank.acc,self.spatial.accessions) or not np.array_equal(self.known,self.spatial.support):
   raise ValueError('Incorrect molecular bank or supported proteins')
  self.projected=(Projected(self.spatial,Path(folder)/'latent/projection.npz',head='cover_standard')if projection else None)
  self.role=role
  self.background=None
  if projection and role is not None:
   f=Path(history_file)if history_file else (R if LOCAL else R/'workstation')/'evaluation/rank_weighted.npz'
   if sha(f)!='b81f9c0d4e693b2a341ed18c71dbb77a3455d00f4b91f958d5f4374e92b4bff8':raise ValueError('Invalid historical frequencies')
   with np.load(f,allow_pickle=False)as v:self.background={k:v[k]for k in v.files}
   if not np.array_equal(self.known,self.background['known']):raise ValueError('Different history roles')
  self.info=dict(atlas=self.contact.sha,spatial=PACK_SHA,projected=PROJECTION_SHA if projection else None,
      historical=sha(f)if self.background else None,head='cover_standard'if projection else None,role=role.sources if role is not None else None,
      rk=rdBase.rdkitVersion,numpy=np.__version__,vendor_numpy=VERSIONS['numpy'],scope='Common 2023 bank plus strict structural evidence through 2023',
      script={s:sha(ROOT/s)for s in ('engine/biological_service18.py','engine/atlas_policy18.py','engine/contact_service18.py','evaluation/rank_weighted18.py',
       'registry/geometry/contact23/spatial_cpu.py','registry/geometry/contact23/fusion23.py','registry/geometry/contact23/projection_cpu.py',
       'registry/geometry/contact23/spatial_gate.py','registry/geometry/direct/ligand.py')})
 def compute(self,smiles,packed):
  # Independent recomputation detects salts, normalization and bit-order differences.
  fp,phys,flags=self.spatial.featurize(smiles)
  if not np.array_equal(packed,fp):raise ValueError('Use the single standardized parent with the same stereochemistry as the molecular encoder')
  o,k=keys(smiles);atlas=self.contact.predict(fp,[o],[k])
  a=ranked(self.spatial.score(fp,phys),self.known)
  b=ranked(self.projected.score(fp,phys),self.known)if self.projected is not None else None
  return atlas,a,b,flags
class Dispatch:
 """A temporary per-call context. Only read-only models are shared across queries."""
 def __init__(self,base,inputs,policy,components):
  self.base=base;self.sp=inputs;self.policy=policy;self.components=components
  self.audit=None
 @torch.inference_mode()
 def infer(self,packed,projected):
  # Same non-structural baseline as Calibration.infer, with the component
  # tensors retained for post-fit evidence fusion. The ligand search runs once.
  obj=self.base
  if not np.array_equal(self.sp,packed):raise ValueError('Feature handoff mismatch')
  tracker=obj.chem.search(packed);idx,v=aggregate(obj.chem.vocab,tracker)
  ids=obj.chem.d[idx]
  closest=exact(packed,obj.chem.fp[tracker['index'][:,0]])
  s,x,names,orders=values(obj.model,obj.exposure,obj.lookup,projected,ids,v)
  labels=s.cpu().numpy().astype('i4');xi=x.clamp(-1024,1024).half().cpu().numpy()
  bank=known_bank(dict(columns=names,x=xi,ids=labels),ids,v)
  a=predict_models(obj.heads[:2],xi,names)
  more=union_scores(obj.heads,bank,bank['names'],np.array([True]))
  h,w=admission_probability(a)
  streams=labels.reshape(1,2,PREFIX)
  paths={k:decide(h,w,streams,parameters)for k,parameters in POLICY.items()}
  extras,b,c=merge_streams(streams,a,bank,more,paths['chosen'])
  options={**paths,**extras,**{k:y.cpu().numpy()for k,y in orders.items()}}
  for key,(method,hyp) in obj.dispatch.items():
   args=(b,c,options['chemical_sharp'],options['chemical_combined'],hyp)
   if method=='keep':options[key]=switch.rerank_only(options['preserve_full_high_both'],*args,obj.model.group==2)
   else:options[key]=switch.predict(*args)
  atlas,spatial,projection,flags,src=self.components
  ok=bool(flags['eligible'][0])and not bool(atlas['omitted'][0])
  if src.role is not None:
   from rank_service18 import extend
   options=extend(src.role,options,labels,xi,names,ids,v,c,obj.model.group)
  direct=mass(dict(union_scores=c))
  add=allocate(options,src.known,direct,closest,atlas,spatial,projection)
  if src.background is not None:
   from rank_weighted18 import weighted
   _,_,meta=rule(options['chemical_combined'],options['switch_breadth'],src.known,closest,atlas,'distinct')
   add.update(weighted(src.background,options['rank_priority'],src.known,options['chemical_combined'],
    options['chemical_sharp'],ids,v,b,c,spatial['unsupported_ids'],projection['unsupported_ids'],
    atlas['unsupported'],meta['relative'],meta['margin']))
  if set(add).intersection(options):raise ValueError('Conflicting admission policy')
  if self.policy not in add and self.policy not in ('rank_priority','rank_preserve','rank_coupled','rank_confidence','switch_breadth','chemical_combined'):raise ValueError('Unknown biological policy '+self.policy)
  selected='switch_breadth' if not ok and self.policy in add else self.policy
  if ok:options.update(add)
  if selected not in options:raise ValueError('Requested model is disabled')
  answers=options[selected][0].astype('i4')
  assert len(np.unique(answers))==len(answers)==10
  scores={}
  for key,y,pred in [('receiver',streams,a),('union',b,c)]:
   positive,risk=admission_probability(pred)
   for i,h0,w0 in zip(y.ravel(),positive.ravel(),risk.ravel()):
    dest=scores.setdefault(int(i),{})
    dest[key+'_active_evidence']=float(h0);dest[key+'_weak_evidence']=float(w0)
  for t,x0 in zip(ids.ravel(),v[0]):
   if x0[0]>0:
    dest=scores.setdefault(int(t),{})
    dest.update(analogue_share=float(x0[0])**2,specific_analogue_share=float(x0[2])**2,chemical_active_fraction=float(x0[4]))
  extra=dict(direct_list=streams[0,0],transfer_list=streams[0,1],analogue=ids[0,v[0,:,0]>0],learned_direct=b[0,0])
  def nominate(key,idx,val):
   extra[key]=idx[0]
   for j,(i,u)in enumerate(zip(idx[0],val[0]),1):
    d=scores.setdefault(int(i),{})
    d[key+'_evidence']=float(u);d[key+'_rank']=j
  if ok:
   nominate('contact',atlas['top'],atlas['values']);nominate('contact_nondirect',atlas['unsupported'],atlas['extra_values'])
   for key,m in [('region',spatial),('coverage_projection',projection)]:
    if m is None:continue
    nominate(key,m['ids'],m['scores']);nominate(key+'_nondirect',m['unsupported_ids'],m['unsupported_scores'])
  report={'receiver','switch_breadth','chemical_combined','chemical_sharp','rank_priority','rank_coupled','rank_confidence',selected}
  show={k:y[0].tolist()for k,y in options.items()if k in report or k in add}
  for k in ('rank_priority',selected):
   if k in options:extra[k]=options[k][0]
  self.audit=dict(eligible=ok,alias=bool(flags['identity_alias'][0]),fingerprint_alias=flags['fingerprint_alias'][0].tolist(),
     scaffold_match=bool(flags['scaffold_alias'][0]),closest_reference=float(flags['nearest_morgan'][0]),
     omitted_contacts=int(atlas['omitted'][0]),closest_ligand=float(closest[0]),direct_mass=float(direct[0]),
     requested=self.policy,selected=selected)
  return answers,scores,extra,dict(selected=selected,decisions=show)
