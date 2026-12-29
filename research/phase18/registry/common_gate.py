"""Fit the Phase XVII ligand gate exclusively on nested, jointly held-out evidence.

Only pre-gate fields and votes are computed on the full reviewed roster. The
measured labels are attached to the selected candidates after nomination.
"""
from common_data import *
from receiver18 import _features,order
from deploy18 import commit
from share.transfer_gate import fit_transfer
import torch,time,gc

def get_weights(h):
 path=h.path/'prefit.npz'
 info=json.loads((h.path/'assembled.json').read_bytes())
 assert sha(path)==info['outputs'][label(path)]['sha256']
 w=read(path);np.testing.assert_array_equal(w['donors'],h.donors);np.testing.assert_array_equal(w['library'],h.library)
 return w
def labelled(h,limit=24576):
 # The signed candidate identities refer only to inner held-out measured records.
 x=h.probe;st=h.st;a=read(F/'axis.npz','legacy_to_row');n=20429
 t=a['legacy_to_row'][st['t'][x]].astype('i8');assert np.all(t>=0)
 q=st['i'][x];idx=q.astype('i8')*n+t
 k,inv=np.unique(idx,return_inverse=True);inv=inv.ravel()
 any_active=np.bincount(inv,weights=st['y'][x])>0
 any_weak=np.bincount(inv,weights=1-st['y'][x])>0
 signs=any_active.astype('i1')-any_weak.astype('i1')
 pos=np.unique(k[signs>0]//n)
 chosen=np.sort(np.random.default_rng(2026187).choice(pos,min(len(pos),limit),replace=False)).astype('i4')
 assert not np.isin(chosen,h.library).any()
 return chosen,k,signs

class GateFeatures:
 def __init__(self,h,w,dev):
  self.h=h;self.w=w;self.dev=dev
  n=len(w['library']);d=len(w['donors'])
  self.raw,warm=h.raw,w['library']
  self.library=[]
  for j in range(0,n,4096):
   block=self.raw[warm[j:j+4096]]
   features=_features(block,w)[1][:3]
   if not self.library:self.library=[torch.empty((n,x.shape[1]),device=dev,dtype=torch.float16)for x in features]
   for v,x in zip(self.library,features):v[j:j+len(x)].copy_(torch.from_numpy(x))
  self.members=order.observed_library(n,d,w['lig'],w['target'],w['label'])
  self.eye=sp.eye(d,dtype='f',format='csr')
  self.F,self.C,self.R=[self.tensor(w[k])for k in ('field','conditional','donor_response')]
  self.W=self.tensor(sp.csr_matrix((w['value'],w['j'],w['indptr']),shape=(len(self.F),d)).toarray())
  self.slices=order.available_groups(w['group'])
  self.offset=-torch.arange(n,device=dev,dtype=torch.long)
 def tensor(self,x,dtype=torch.float32):return torch.as_tensor(x,device=self.dev,dtype=dtype)
 def neighbours(self,x):
  code,features=_features(x,self.w);knn={}
  for k,a,b in zip(('chemical','profile','response'),features[:3],self.library):
   query=self.tensor(a,torch.float16)
   sim=query@b.T if self.dev=='cuda'else (query.float()@b.float().T).half()
   bins=sim.contiguous().view(torch.int16).to(torch.int32)
   key=torch.where(bins<0,-32768-bins,bins).long()*sim.shape[1]+self.offset
   pos=key.topk(10,1).indices
   knn[k]=sim.gather(1,pos).float().cpu().numpy()
   knn[k+'_ids']=pos.cpu().numpy();del sim,bins,key
  near,votes=order.labelled_votes(self.members,knn,self.eye)
  return self.tensor(code),near,self.tensor(np.stack(votes,axis=1))
 @torch.inference_mode()
 def record(self,queries,forced=None):
  z,near,votes=self.neighbours(self.raw[queries])
  response=z[:,1]@self.C.T
  field=z[:,0]@self.F.T+.30*response
  linked=z[:,1]@self.R.T
  mixed=.25*sum(votes[:,k]for k in range(4))@self.W.T
  ids=order.proposals(field,mixed,self.slices)
  if forced is not None:
   # This optional channel is reserved for training diagnostics.
   raise ValueError('Forced positives are disabled')
  pos=ids.flatten(1)
  raw=torch.zeros((*ids.shape,12),device=self.dev,dtype=torch.float32)
  for j,val in zip((0,2,3),(field,response,linked)):raw[...,j]=val.gather(1,pos).reshape(ids.shape)
  for j in range(6):raw[...,6+j]=(votes[:,j]@self.W.T).gather(1,pos).reshape(ids.shape)
  return raw.cpu().numpy(),ids.cpu().numpy(),near
def extract(prefix,fold,device,batch=96):
 assert fold in PSEUDO
 d=dataset(prefix,fold);dest=d/'examples.npz';receipt=d/'gate_features.json'
 if receipt.is_file():
  z=json.loads(receipt.read_bytes())
  assert z['outputs'][label(dest)]['sha256']==sha(dest)and z['inputs'][label(d/'assembled.json')]['sha256']==sha(d/'assembled.json')
  print('Verified prior gate features',prefix,fold,flush=True);return
 h=bank(prefix,fold);w=get_weights(h);queries,key,signs=labelled(h)
 start=time.perf_counter()
 gen=GateFeatures(h,w,device)
 rows={k:[]for k in ('query','index','raw','near','label')};counts=np.zeros(3,'i8')
 for j in range(0,len(queries),batch):
  qs=queries[j:j+batch];raw,ix,near=gen.record(qs)
  code=qs[:,None,None].astype('i8')*20429+ix
  loc=np.searchsorted(key,code).clip(max=len(key)-1)
  labels=np.where(key[loc]==code,signs[loc],0).astype('i1')
  use=(labels>0).any((1,2));counts+=(labels>0).any(2).sum(0)
  for k,v in zip(rows,(qs,ix.astype('i2'),raw,near,labels)):rows[k].append(v[use])
  if j%(batch*96)==0:print(prefix,fold,'gate queries',j+len(qs),len(queries),'elapsed',round(time.perf_counter()-start,1),flush=True)
 packs={k:np.concatenate(v)for k,v in rows.items()}
 assert len(packs['query'])>100 and np.isfinite(packs['raw']).all()and (packs['label']>0).any((1,2)).all()
 npz(dest,**packs,metadata=w['metadata'])
 print(prefix,fold,'eligible',len(packs['query']),'represented',counts,flush=True)
 final(f'full/phase17/fits/{prefix}/{fold}/gate_features',
    [W/'common_gate.py',W/'receiver18.py',W/'common_data.py',S/'share/candidate_order.py',S/'share/inductive_head.py',S/'share/ligand_transfer.py'],
    [d/'assembled.json',d/'indices.npz',F/'axis.npz',BANK,R17/'study.npz'],[dest],candidate_groups=counts.tolist(),eligible_queries=len(packs['query']),
    sampled_positive_queries=len(queries),episode=fold,seed=2026187,elapsed=time.perf_counter()-start,device=device)
def examples(prefix,dev):
 arrays=[];diagnostics=[]
 for fold in PSEUDO:
  d=dataset(prefix,fold);dest=d/'examples.npz'
  assert json.loads((d/'gate_features.json').read_bytes())['outputs'][label(dest)]['sha256']==sha(dest)
  x=read(dest);a=x['metadata'][x['index']]
  arrays.append((x['raw'],a,x['near'],x['label']))
  diagnostics.append(dict(fold=fold,n=len(a),positives=int((x['label']>0).sum()),weak=int((x['label']<0).sum())))
 v=tuple(torch.as_tensor(np.concatenate(b),device=dev)for b in zip(*arrays))
 return v,diagnostics
def joint(prefix,device):
 h=bank(prefix,'full');w=get_weights(h)
 manifest=D/(prefix+'.json')
 if manifest.is_file():
  z=json.loads(manifest.read_bytes())
  assert z['sha256']==sha(D/(prefix+'.npz'))
  print('Verified completed gate',prefix,flush=True);return
 x,diagnostics=examples(prefix,device)
 settings=dict(ranking=3.,regularization=.04,seed=772,epochs=8)
 net,trace=fit_transfer(*x,**settings)
 assert len(trace)==8 and np.isfinite(trace).all()
 for k,v in net.state_dict().items():w['gate_'+k]=v.detach().cpu().numpy()
 print(prefix,'fitted gate',diagnostics,'train losses',np.round(trace,4),flush=True)
 inputs=[h.path/'assembled.json',D/(prefix+'_training.npz'),h.path.parent/'splits.json',*[dataset(prefix,fold)/'gate_features.json'for fold in PSEUDO]]
 commit(prefix,inputs,w,dict(family='clean_receiver',gate_fit=settings,gate_examples=diagnostics,gate_loss=trace,
    cohort=prefix,torch=str(torch.__version__),calibration='2048 training references, full reviewed breadth, .95/.999 training tails by support group.'),
    source=[W/'common_gate.py',S/'share/transfer_gate.py',S/'share/inductive_order.py',W/'receiver18.py'])
def main():
 p=argparse.ArgumentParser()
 p.add_argument('prefix',nargs='+',choices=COHORTS)
 p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--batch',type=int,default=96)
 p.add_argument('--fold',choices=[*PSEUDO,'all','commit'],default='all')
 args=p.parse_args()
 if args.device=='cuda':
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  torch.cuda.set_per_process_memory_fraction(min(.95,3.2*2**30/torch.cuda.get_device_properties(0).total_memory))
 for prefix in args.prefix:
  for fold in PSEUDO:
   if args.fold in ('all',fold):extract(prefix,fold,args.device,args.batch)
   gc.collect()
  if args.fold in ('all','commit'):joint(prefix,args.device)
if __name__=='__main__':main()

