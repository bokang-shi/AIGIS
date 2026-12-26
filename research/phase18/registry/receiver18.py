"""Reviewed-wide portable scoring for archived or independently fitted human donor banks.

Receiver(bundle, molecule_bank, device='cuda').predict(raw, k=10) is the main API.
raw has 384 projected components per molecule, with the frozen signed grouping used
in Phase XVII. The arrays passed to this module contain no test outcomes or test IDs.
The receiver never infers biochemical activity from missing information.
"""
from __future__ import annotations
import hashlib,importlib,json,sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
# The original pure tensor modules are available in the archive checkout.
# For standalone deployments the same modules ship with the AIGIS package.
def _code():
 archive=Path(__file__).resolve().parents[2]/'phase17_2026-12-20/protein'
 if (archive/'share/conditional_index.py').is_file():
  if str(archive)not in sys.path:sys.path.insert(0,str(archive))
  return 'share.'
 return 'aigis.phase17.protein.'
_MODULE=_code()
def _imp(k):return importlib.import_module(_MODULE+k)
head=_imp('inductive_head')
order=_imp('candidate_order')
fusion=_imp('retrieval_fusion')
slots=_imp('source_competition')
ConditionalIndex=_imp('conditional_index').ConditionalIndex
ActivityIndex=_imp('rank_null').ActivityIndex
TransferGate=_imp('transfer_gate').TransferGate
VIEWS=('chemical','profile','response','hybrid')
REVIEWED='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
def _hash(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def _validate(x):
 a=np.asarray(x,dtype='f')
 if a.ndim!=2 or a.shape[1]!=384 or not len(a)or not np.isfinite(a).all()or np.any(~np.any(a!=0,axis=1)):
  raise ValueError('Expected nonempty, finite Phase XVII molecular projections of shape [n,384].')
 return a
def projection(graph,language):
 """Deterministic 2048+768 to 256+128 signed projection from the frozen encoders."""
 out=[];rng=np.random.default_rng(41771)
 for matrix,n,k in [(graph,2048,256),(language,768,128)]:
  x=np.ascontiguousarray(matrix,dtype='f')
  if x.ndim!=2 or x.shape[1]!=n:raise ValueError('Incompatible molecular-encoder output.')
  idx=rng.permutation(n);sign=rng.choice(np.array([-1.,1.],'f'),n)
  out.append((x[:,idx]*sign).reshape(len(x),n//k,k).sum(1))
 return _validate(np.ascontiguousarray(np.column_stack(out)))
def _codes(x,w):
 return np.concatenate([head.encode(x,w,f'm{i}_') for i in range(int(w['encoders']))],axis=2)
def _features(x,w):
 q=_codes(x,w)
 c=head.dose_code(x,w)[:,:-1]
 p,r=[head.unit(q[:,i])for i in range(2)]
 hybrid=np.column_stack([v*np.sqrt(np.float32(scale))for v,scale in [(c,.45),(p,.4),(r,.15)]])
 return q,(c,p,r,hybrid)
def _strata(library,d,ligand,t,source):
 row=np.unique(ligand.astype('i8')*d+t)//d
 k=np.bincount(row,minlength=library)
 if np.min(k)<1:raise ValueError('Every library molecule must have a measured record.')
 return 3*source.astype('i4')+(k>1)+(k>4)

class Receiver:
 """A frozen local score, training-reference allocation and within-evidence ordering.

 Multiple bundles can reuse the same memory-mapped molecule bank. Only the selected
 training rows are read. Default tied-neighbour ordering is increasing library index.
 Set tie_policy='native' to request the PyTorch topk procedure in archived scoring.
 """
 def __init__(self,bundle,molecule_bank,device='cpu',tie_policy='index',verify=True):
  file=Path(bundle)
  if tie_policy not in ('index','native'):raise ValueError('Unknown tie policy')
  self.tie=tie_policy;self.device=torch.device(device)
  receipt=json.loads(file.with_suffix('.json').read_bytes())
  self.fingerprint=receipt['sha256']
  if verify and _hash(file)!=self.fingerprint:raise ValueError('Fitted receiver digest mismatch')
  with np.load(file,allow_pickle=False)as f:w={k:f[k]for k in f.files}
  self.fit=str(w['fit']);self.acc=w['acc'];self.legacy=w['legacy']
  self.axis=hashlib.sha256(('\n'.join(self.acc)+'\n').encode('ascii')).hexdigest()
  if self.axis!=str(w['axis_sha256'])or self.axis!=REVIEWED or self.fit!=receipt['fit']:
   raise ValueError('Receiver identity mismatch')
  self.group=w['group'].astype('i4');self.donors=w['donors'];self.library=w['library']
  self.observations=w['metadata'][:,14].astype('i4')
  self.quality=w['metadata'][:,[8,9,10,15]].copy()
  n,d=len(self.acc),len(self.donors)
  if len(np.unique(self.acc))!=n or n!=20429 or self.legacy.shape!=(n,):raise ValueError('Incompatible reviewed axis')
  if not np.array_equal(self.group==2,self.observations>0):raise ValueError('Incorrect donor group')
  if not np.array_equal(np.sort(self.legacy[self.group==2]),np.sort(self.donors[np.isin(self.donors,self.legacy)])):
   raise ValueError('Historical donor index mismatch')
  self.n=n
  self.I=sp.eye(d,format='csr',dtype='f')
  self.g=self.tensor(self.group,torch.long)
  self.parts=slots.partition_indices(self.g)
  self.slices=order.available_groups(self.group)
  self.W=self.tensor(sp.csr_matrix((w['value'],w['j'],w['indptr']),shape=(n,d)).toarray())
  self.F,self.C,self.D,self.M=[self.tensor(w[k])for k in ('field','conditional','donor_response','metadata')]
  self.breadth=self.tensor(w['breadth'])
  self.shift,self.scale=[self.tensor(x[self.group])for x in w['calibration']]
  if not torch.all(self.scale>0):raise ValueError('Calibration scales are not positive')
  self.gate=TransferGate()
  self.gate.load_state_dict({k[5:]:torch.from_numpy(v)for k,v in w.items()if k.startswith('gate_')})
  self.gate.to(self.device).eval()
  self.w={k:v for k,v in w.items()if k.startswith(('m0_','m1_','m2_','m3_','graph_','language_'))or k in ('dose_bias','encoders')}
  self.bank=np.load(molecule_bank,mmap_mode='r',allow_pickle=False)
  if self.bank.ndim!=2 or self.bank.shape[1]!=384 or self.bank.dtype!=np.float32 or self.library.min()<0 or self.library.max()>=len(self.bank):
   raise ValueError('Supply the matching Phase XVII molecule bank')
  self.bank_hash=str(w['library_sha256'])
  self._index(w,verify)
 def tensor(self,x,dtype=torch.float32):return torch.as_tensor(x,dtype=dtype,device=self.device)
 @torch.inference_mode()
 def _index(self,w,verify):
  size=len(self.library);width=len(self.donors)
  labels=[w[k] for k in ('lig','target','label')]
  self.membership=order.observed_library(size,width,*labels)
  activity=ActivityIndex.create(size,width,*labels,self.device)
  self.ref=ConditionalIndex(activity,_strata(size,width,*labels[:2],w['source']))
  self.refdata=[];h=hashlib.sha256()
  for a in range(0,size,4096):
   rows=self.library[a:a+4096]
   x=_validate(self.bank[rows])
   if verify:h.update(x.tobytes(order='C'))
   _,vectors=_features(x,self.w)
   if not self.refdata:self.refdata=[torch.empty((size,v.shape[1]),device=self.device,dtype=torch.float16)for v in vectors]
   for bank,v in zip(self.refdata,vectors):bank[a:a+len(x)].copy_(torch.from_numpy(v))
  if verify and h.hexdigest()!=self.bank_hash:raise ValueError('Wrong molecular library or row order')
  self._rev=-torch.arange(size,dtype=torch.int64,device=self.device)
 def _knn(self,sim):
  if self.tie=='native':return sim.topk(10,dim=1)
  # Convert binary16 to a monotone integer. Subtract index to break exact
  # ties, preserving every non-tied order and the conservative null counts.
  v=sim.contiguous().view(torch.int16).to(torch.int32)
  key=torch.where(v<0,-32768-v,v).long()*sim.shape[1]+self._rev
  pos=key.topk(10,1).indices
  return sim.gather(1,pos),pos
 @torch.inference_mode()
 def prepare(self,raw):
  x=_validate(raw);q,feat=_features(x,self.w)
  knn={};excess=[]
  for name,a,b in zip(VIEWS,feat,self.refdata):
   v=self.tensor(a,torch.float16)
   sim=(v@b.T)if self.device.type=='cuda'else (v.float()@b.float().T).half()
   if name!='hybrid':
    value,pos=self._knn(sim)
    knn[name]=value.float().cpu().numpy();knn[name+'_ids']=pos.cpu().numpy()
   if name in ('chemical','hybrid'):
    z=self.ref.evaluate(sim,all=False)
    excess.append((z[:,:2]-float(np.log(20.))).clamp_min(0).half().float())
   del sim
  marked=.25*(excess[0].sum(1)+excess[1].sum(1))
  near,votes=order.labelled_votes(self.membership,knn,self.I)
  return q,near,np.stack([*votes,marked.cpu().numpy()],axis=1),knn
 @torch.inference_mode()
 def evidence(self,codes,near,votes):
  q,dist,donor=map(self.tensor,(codes,near,votes))
  response=q[:,1]@self.C.T
  linked=q[:,1]@self.D.T
  field=q[:,0]@self.F.T+.30*response
  terms=donor@self.W.T
  v,z=terms[:,:6],terms[:,6]
  raw=field.new_zeros((len(q),self.n,12))
  raw[...,0]=field;raw[...,2]=response;raw[...,3]=linked;raw[...,6:]=v.transpose(1,2)
  local=self.gate(raw[:,None],self.M[None,None].expand(len(q),1,-1,-1),dist)[0][:,0]
  props=order.proposals(field,.25*sum(v[:,j]for j in range(4)),self.slices)
  seed=props[:,0,:5];cat=(field-self.shift)/self.scale
  strength=(3.*cat.gather(1,seed)).softmax(1)
  breadth=(strength*self.breadth[seed].clamp_min(1.).log()).sum(1,keepdim=True)
  extra=.125*breadth*(self.g==0)[None,:]
  row=torch.arange(len(q),device=self.device)[:,None,None]
  slot=order.rerank(cat+extra,props,local[row,props])
  prior=fusion.prior_order(slot,cat+(local-field)/self.scale+extra)
  template,within=fusion.messages(prior,local,self.g,z)
  return dict(template=template,within=within,field=field,response=response,transported=linked,local=local,excess=z,
              observed=.5*(v[:,0]+v[:,1]),active=.5*(v[:,2]+v[:,3]),residual=.5*(v[:,4]+v[:,5]),prior=prior)
 @torch.inference_mode()
 def ranked(self,evidence,k):
  if type(k)!=int or not (1<=k<=512):raise ValueError('k must be an integer in 1..512')
  template=evidence['template'];within=evidence['within']
  # Use the released implementation through k=64. The large-k branch avoids
  # an O(k^2) per-query triangular tensor for nomination sweeps.
  order_template=template.topk(k,dim=1)
  if k<=64:choice=slots.source_slots(template,self.parts,k)
  else:
   g=self.g[order_template.indices]
   rank=sum((g==j)*(g==j).cumsum(1)for j in (0,1,2))-1
   choice=g*k+rank
  inside=slots.inside_groups(within,self.parts,k)
  top=inside.gather(1,choice)
  return top,order_template.values,choice,inside
 @torch.inference_mode()
 def predict(self,raw,k=10,batch=32):
  """Return candidate order and auditable score components on the full reviewed axis.

  Results are sorted by allocated slot. The within-group score is comparable
  inside each evidence group. It is not an activity probability or affinity.
  """
  x=_validate(raw)
  if type(batch)!=int or batch<1 or batch>256:raise ValueError('batch must be in 1..256')
  out={}
  for j in range(0,len(x),batch):
   code,near,votes,knn=self.prepare(x[j:j+batch])
   ev=self.evidence(code,near,votes)
   top,allocation,choice,_=self.ranked(ev,k)
   s={v:y.gather(1,top).cpu().numpy()for v,y in ev.items()}
   s['top']=top.cpu().numpy().astype('i4')
   s['score']=s.pop('within')
   s['allocation']=allocation.cpu().numpy()
   s['within_rank']=(choice%k+1).cpu().numpy().astype('i4')
   s['group']=self.group[s['top']];s['support']=self.observations[s['top']]
   s['legacy']=self.legacy[s['top']];s['quality']=self.quality[s['top']]
   for key in ('chemical','profile','response'):
    s[key+'_neighbour']=self.library[knn[key+'_ids']];s[key+'_cosine']=knn[key]
   for key,y in s.items():out.setdefault(key,[]).append(y)
  final={key:np.concatenate(arr)for key,arr in out.items()}
  if not all(np.isfinite(z).all()for z in final.values()):raise ArithmeticError('Nonfinite candidate output')
  final.update(accession=self.acc[final['top']],axis_sha256=np.asarray(self.axis),fit=np.asarray(self.fit),fit_sha256=np.asarray(self.fingerprint))
  return final

