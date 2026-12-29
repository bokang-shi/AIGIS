"""Fresh-query, development-only Independent Prediction over the reviewed human axis.

Export a completed retrospective learner once. Query-time opening and prediction
use the fitted donor rows, versioned protein features and immutable model files.
No held labels, membership mask or benchmark-specific query identifiers are loaded.
"""
from transfer18 import *
from typing import Optional
from dataclasses import dataclass
FORMAT='aigis/candidate-admission/1'
PRINT_SHA='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
def locations(folder):
 models={k:folder/(k+'.pt')for k in VARS}
 trees={k:folder/'trees'/(k+'.lgb')for k in ('recover','choice')}
 return models,trees
def registry():
 assets={k:A/'full'/k for k in ('axis.npz','esm.npy','esm.json','pfam.npz','pfam_meta.npz','interpro.npz','interpro_meta.npz','embeddings.npz')}
 assets['shape.npz']=I/'structure/shape.npz'
 return {k:sha(p)for k,p in assets.items()}
def runtime_sources():
 scripts=[HERE/file for file in ('admit.py','episodes18.py','slate18.py','competition18.py','transfer18.py','admission_api18.py')]
 engine=[HERE.parent/'engine'/p for p in ('paths18.py','panel18.py','pred18.py','route18.py')]
 return code_id(scripts+engine)
def export(name,tiny=False):
 """Freeze a compact donor-only index beside the committed weights."""
 if name not in PANELS:raise ValueError('Only the three discovery donor banks are supported')
 ref=panel(name)
 folder=WEIGHTS/name/('smoke'if tiny else 'committee')
 if tiny:ref=small_panel(ref)
 base=training(ref);source=name+('_smoke'if tiny else '')
 models,trees=locations(folder)
 final=load(REPORT/(source+'_complete.json'))
 assert final['identity']==inference_source(name,ref,models,trees)
 profile=load(REPORT/name/(name+'_sequence_0'+('_smoke'if tiny else '')+'.json'))
 if not tiny:assert profile['identity']['training']==bank_id(base)
 assets=registry()
 for path,value in profile['identity']['assets'].items():assert assets[Path(path).name]==value
 assert np.intersect1d(ref['hold'],base['target']).size==0
 assert not np.intersect1d(axis()['seq_group'][ref['hold']],axis()['seq_group'][base['target']]).size
 train=folder/'fitted_donors.npz';save(train,**base)
 descriptor=dict(format=FORMAT,cohort=name,fixture=tiny,bank_sha=bank_id(base),donors=sha(train),
   axis_id=str(axis()['axis_sha256']),registry=assets,weights=final['identity']['models'],code=runtime_sources(),
   modalities=['r2','feat','path','pairs','torsion'],axis_count=int(base['n']),donor_ligands=len(base['lig']),
   donor_proteins=len(np.unique(base['target'])),scope='retrospective human development',methods=list(METHODS))
 out=folder/'deployment.json';write(out,descriptor)
 return out
@dataclass(frozen=True)
class Neighbours:
 """Local donor-ligand row positions in this exact fitted reference index."""
 bank_sha:str
 index:np.ndarray
 similarity:np.ndarray
 def validate(self,expected,size,n):
  if self.bank_sha!=expected:raise ValueError('Nearest-neighbour index belongs to a different fitted donor bank')
  j=self.index;s=self.similarity
  if j.shape!=s.shape or j.shape!=(n,2,128):raise ValueError('Need two ordered views with 128 neighbours per query')
  if j.dtype.kind not in 'iu' or j.min()<0 or j.max()>=size:raise ValueError('Invalid local donor row')
  if (np.diff(np.sort(j.astype('i8'),axis=2),axis=2)==0).any():raise ValueError('Repeated donor in a single view')
  if s.dtype.kind!='f'or not np.isfinite(s).all()or s.min()<0 or s.max()>1.00001 or np.any(np.diff(s,axis=2)>0):
   raise ValueError('Expected finite descending Tanimoto values')
  return np.asarray(j,dtype='i4'),np.asarray(s,dtype='f')
 def select(self,rows):return Neighbours(self.bank_sha,self.index[rows],self.similarity[rows])
 def persist(self,path):save(Path(path),bank_sha=self.bank_sha,index=self.index,similarity=self.similarity)
 @classmethod
 def open(cls,path):
  f=read(Path(path),'index','bank_sha','similarity')
  return cls(str(f['bank_sha']),f['index'],f['similarity'])
@dataclass(frozen=True)
class Predictions:
 axis_id:str
 bank_sha:str
 method:str
 query_ids:tuple
 top:np.ndarray
 top_scores:np.ndarray
 margin_to_first_excluded:np.ndarray
 uniprot:np.ndarray
 legacy_index:np.ndarray
 rows:tuple
 def persist(self,path):
  save(Path(path),axis_sha256=self.axis_id,bank_sha=self.bank_sha,method=self.method,query_ids=np.asarray(self.query_ids),
   top=self.top,order=self.top[:,:10],top_scores=self.top_scores,margin=self.margin_to_first_excluded,
   uniprot=self.uniprot,legacy_index=self.legacy_index)
  write(Path(path).with_suffix('.candidates.json'),self.rows)
class Admission:
 """A reusable query-only interface. Every prediction uses a one-query forward pass."""
 def __init__(self,manifest,device='cuda',*,allow_fixture=False):
  folder=Path(manifest).parent;cfg=load(Path(manifest));self.device=device
  if cfg['format']!=FORMAT or cfg['code']!=runtime_sources():raise ValueError('Unexpected code or manifest version')
  if cfg['fixture']and not allow_fixture:raise ValueError('Fixture is for a self-test only')
  if device not in ('cpu','cuda')or(device=='cuda'and not torch.cuda.is_available()):raise ValueError('Device unavailable')
  if cfg['registry']!=registry()or cfg['axis_id']!=str(axis()['axis_sha256']):raise ValueError('Wrong protein registry')
  file=folder/'fitted_donors.npz';models,trees=locations(folder)
  if sha(file)!=cfg['donors']or {k:sha(f)for k,f in {**models,**trees}.items()}!=cfg['weights']:raise ValueError('Donor data or weights changed')
  f=read(file,*SOURCE,'n');f['n']=int(f['n'])
  if f['n']!=len(axis()['acc'])or bank_id(f)!=cfg['bank_sha']:raise ValueError('Index mismatch')
  self.models,self.trees,self.names=bundle(models,trees,device)
  self.cfg=cfg;self.f=f;self.bank_sha=cfg['bank_sha'];self.axis_id=cfg['axis_id'];self._bank=None;self._reference=None
 @torch.inference_mode()
 def search(self,packed):
  """packed must be uint8 [queries, 5, 256], in the export's fingerprint order."""
  packed=np.asarray(packed)
  if packed.dtype!=np.uint8 or packed.ndim!=3 or packed.shape[1:]!=(5,256)or not len(packed):raise ValueError('Binary fingerprint shape or dtype')
  if not np.all(np.any(packed,axis=(1,2))):raise ValueError('Empty query fingerprint')
  if self._reference is None:
   file=D/'prints.npy'
   if sha(file)!=PRINT_SHA:raise ValueError('Donor fingerprints changed')
   self._reference=np.load(file,mmap_mode='r')[self.f['lig']]
  # Each fingerprint comparison is exact in single precision. No query is a donor.
  j,s=inner_nn(self._reference,np.ascontiguousarray(packed),self.device)
  return Neighbours(self.bank_sha,j,s)
 def _features(self,j,s):
  if self._bank is None:
   self._bank=FeatureBank(self.f,j,s,self.device)
   return self._bank
  # Protein kernels, donor chemistry and reference support do not depend on other queries.
  bank=copy.copy(self._bank);d,bank.r,counts,bank.aux=responses(self.f,j,s)
  assert np.array_equal(bank.d,d)and all(np.array_equal(counts[k],v)for k,v in bank.counts.items())
  bank.q=len(j)
  return bank
 def _records(self,query_id,method,bank,q,x,votes,order,margin):
  z=axis();i=order.cpu().numpy();d=bank.d;loc={int(k):v for v,k in enumerate(d)}
  view=x[0,order].float().cpu().numpy()
  rank_values={k:v[0,order].cpu().numpy()for k,v in votes.items()}
  donor_axis=hasharrays(d)
  contributed=tensor((bank.r['pos0'][q]+bank.r['neg0'][q]>0),self.device)
  related=(bank.kernels['multiview','sum'][:,order]>0)&contributed[:,None]
  nlinks=related.sum(0).cpu().numpy()
  rows=[]
  for slot,index in enumerate(i):
   row=loc.get(int(index));t=int(z['t'][index]);acc=str(z['acc'][index])
   values={k:float(v[slot])for k,v in rank_values.items()}
   values.update(protein_conditioned=values['admission'],selected=values[method],margin=float(margin[slot]))
   direct=(0.,0.)if row is None else tuple(float(bank.r[key][q,row])for key in ('pos0','neg0'))
   # These values are log-compressed projected mass, aligned with p_multiview_sum_* in training.
   projected=tuple(float(view[slot,self.names.index('p_multiview_sum_'+k)])for k in ('active','weak'))
   count=(0,0)if row is None else tuple(int(bank.counts[k][row])for k in ('active_ligands','weak_ligands'))
   rows.append(admit.record(query_id,acc,self.axis_id,t if t>=0 else None,'admit18_'+method,values,
    direct=direct,donor=projected,support=(*count,int(nlinks[slot])),
    sequence='sha256:'+str(z['seq_sha256'][index]),embedding='esm-full:'+acc,donor_axis=donor_axis,
    links={'domain':'interpro:'+acc,'transfer':'multiview:'+acc}))
  return rows
 @torch.inference_mode()
 def predict(self,query_ids,*,packed=None,neighbours:Optional[Neighbours]=None,method='admission',k=10):
  """Return selected candidates and score gaps to rank k+1. Margins are not probabilities."""
  if type(k)is not int or not 1<=k<self.f['n']:raise ValueError('Need a positive candidate budget with at least one unshown protein')
  if method not in METHODS:raise ValueError('Unknown admission rule')
  if isinstance(query_ids,str):raise ValueError('Provide one ID per row')
  qids=tuple(query_ids)
  if not qids or any(not isinstance(q,str)or not q.strip()for q in qids)or len(set(qids))!=len(qids):raise ValueError('Supply distinct nonempty query keys')
  if (packed is None)==(neighbours is None):raise ValueError('Supply exactly one input representation')
  if packed is not None:neighbours=self.search(packed)
  j,s=neighbours.validate(self.bank_sha,len(self.f['lig']),len(qids))
  bank=self._features(j,s)
  top=[];scores=[];delta=[];rows=[];known=bank.static['x_known']>0
  for q,query_id in enumerate(qids):
   x,names,v,raw=bank.batch(q,q+1)
   if list(names)!=self.names:raise ValueError('Feature alignment changed')
   votes=assess(x,v,raw,self.models,self.trees,known)
   if not torch.isfinite(votes[method]).all():raise ValueError('Nonfinite competition scores')
   value=votes[method][0];key=value.double()+bank.tie.double()*1.e-11
   order=key.topk(k+1,dim=0).indices
   u=value[order].float().cpu().numpy();gap=u[:-1]-u[-1]
   top.append(order[:-1].int().cpu().numpy());scores.append(u[:-1]);delta.append(gap)
   rows.append(self._records(query_id,method,bank,q,x,votes,order[:-1],gap))
  t=np.stack(top);score=np.stack(scores)
  assert np.all(np.diff(np.sort(t,axis=1),axis=1)>0)and np.all(np.diff(score,axis=1)<=0)
  return Predictions(self.axis_id,self.bank_sha,method,qids,t,score,np.stack(delta),axis()['acc'][t],axis()['t'][t],tuple(rows))
def smoke(name,tiny):
 """Run on a previously committed development fit using fingerprints alone."""
 path=export(name,tiny);stamp('exported',path)
 device='cpu'if tiny else 'cuda'
 if device=='cuda':
  torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
  torch.set_float32_matmul_precision('high')
 model=Admission(path,device,allow_fixture=tiny)
 # The validation harness uses discovery fingerprints to check that exported inference
 # reproduces the archived development output. It never supplies measured associations.
 if name=='offaxis':fp=read(I/'evaluation/offaxis.npz','five')['five'][:3]
 else:
  s,b=split(name);u=np.unique(s['i'][b['te']])[:3]
  fp=np.load(D/'prints.npy',mmap_mode='r')[u]
 ids=['probe-a','probe-b','probe-c'];cache=model.search(fp)
 folder=path.parent
 file=folder/'test_neighbours.npz';cache.persist(file);cache=Neighbours.open(file)
 first=model.predict(ids,neighbours=cache,k=12)
 rev=model.predict(ids[::-1],packed=fp[::-1],k=12)
 one=model.predict(ids[:1],packed=fp[:1],k=12)
 for observed,actual in [(rev,[2,1,0]),(one,[0])]:
  np.testing.assert_array_equal(observed.top,first.top[actual]);np.testing.assert_array_equal(observed.top_scores,first.top_scores[actual])
  assert observed.rows==tuple(first.rows[k]for k in actual)
 try:model.predict(ids,neighbours=Neighbours('unexpected',cache.index,cache.similarity))
 except ValueError as exc:assert 'different fitted'in str(exc)
 else:raise AssertionError('Wrong bank accepted')
 output=folder/'test_predictions.npz';first.persist(output)
 label=name+('_smoke'if tiny else '')
 stem='smoke_admission'if tiny else 'admit18_admission'
 original=read(RESULT/label/(stem+'.npz'),'top','top_scores')
 match=int((first.top==original['top'][:3,:12]).sum())
 diff=float(np.max(np.abs(first.top_scores-original['top_scores'][:3,:12])))
 report=dict(fixture=tiny,cohort=name,shape=list(first.top.shape),independent=True,missing_legacy=int((first.legacy_index<0).sum()),
    deterministic_neighbour_replay=True,wrong_bank_rejected=True,archived_matches=match,archived_slots=first.top.size,
    max_sorted_score_diff=diff,manifest_sha=sha(path),results_sha=sha(output),examples_sha=sha(output.with_suffix('.candidates.json')))
 write(REPORT/(label+'_deployment.json'),report);stamp('admission API',report)
if __name__=='__main__':
 args=[s for s in sys.argv[1:]if not s.startswith('--')]or [PANELS[SLOT-1]]
 torch.set_num_threads(min(TH,6))
 for name in args:smoke(name,'--smoke'in sys.argv)

