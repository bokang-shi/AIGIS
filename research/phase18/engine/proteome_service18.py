"""Scoring-only interface for a date-screened experimental calibration.

The deployment package contains fitted, screened reference chemistry,
response summaries, receptor profiles and tree heads. Only the pack() step
reads the authorized development tables. No test data are needed to score.
"""
from panel18 import *
from scipy.sparse import csr_matrix
from pathvotes18 import donor_tables,aggregate
from episodic18 import design
from interfit18 import load_models,predict_models,union_scores,merge_streams,admission_probability,known_bank,decide,POLICY
from seats18 import values,relations,PREFIX
from receiver_scores import Receiver
from prior18 import Exposure
from calibrated18 import Reference
import switch18 as switch
import torch
BASE=(R if LOCAL else R/'workstation')/'publication'/'models'
BUILD=BASE/'seats_material'
PACK_KEYS=('ones','positive','exact','endpoint','potency','density')
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
def bank_paths():
 d=A/'date'if LOCAL else I/'registry/date'
 return [d/k/'common.npz'for k in ('deploy','presence','reference')]
def pack():
 from registration18 import query_panel
 from seats18 import match
 if SCOPE!='publication':raise ValueError('Build the screened bank only')
 if (J/'materials.json').is_file():verified('materials');return
 p=query_panel('offaxis');a=design(p);d=a['d'];n=len(d)
 assert sha(I/'evaluation/publication_guard18.npz')==GUARD
 assert len(p['tr'])==328497 and n==1593 and len(p['lig'])==238471
 m=Receiver(bank_paths()[0],D/'molecule.npy',device='cpu')
 check=match(p,m,bank_paths()[0]);assert np.array_equal(p['lig'],m.library)
 tab=donor_tables(p,a,dict(train=np.ones(len(a['t']),bool),donors=np.arange(n)))
 first=tab[PACK_KEYS[0]]
 for k in PACK_KEYS:
  assert np.array_equal(tab[k].indices,first.indices)and np.array_equal(tab[k].indptr,first.indptr)
 vocab=BUILD/'weights.npz';fp=BUILD/'reference.npy'
 X,_=five(p)
 arr(fp,X)
 count=np.stack([np.unpackbits(X[j:j+1],axis=2).sum(2)[0]for j in range(1)]) # physical reference check
 bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 pop=np.empty(X.shape[:2],'i4')
 for j in range(0,len(X),4096):pop[j:j+4096]=bits[X[j:j+4096]].sum(2)
 assert np.array_equal(pop[0],count[0])
 save(vocab,d=d,population=pop,j=first.indices,i=first.indptr,shape=first.shape,rates=tab['rates'],support=tab['support'],
      **{k:tab[k].data for k in PACK_KEYS})
 meta=BUILD/'materials.json';write(meta,dict(fit='common',events=check,donors=n,ligands=len(X),axis=m.axis,guard=GUARD,mode='Independent Prediction',
      bank=[sha(f)for f in bank_paths()],sha256={f.name:sha(f)for f in (vocab,fp)},feature_count=int(X.shape[1])))
 done('materials',[meta,vocab,fp],identity=check)
class Evidence:
 """Five-fingerprint exact similarities over the screened common library."""
 def __init__(self,folder,device='cpu'):
  card=load(folder/'materials.json');self.device=device
  if card['guard']!=GUARD or card['axis']!=str(axis()['axis_sha256']):raise ValueError('Wrong publication cohort')
  for k,h in card['sha256'].items():
   if sha(folder/k)!=h:raise ValueError('Corrupt chemistry asset '+k)
  if card['bank']!=[sha(f)for f in bank_paths()]:raise ValueError('Receptor and ligand reference disagree')
  z=read(folder/'weights.npz')
  self.fp=np.load(folder/'reference.npy',mmap_mode='r')
  self.d=z['d'];self.pop=z['population'];self.vocab={}
  if tuple(self.fp.shape)!=(card['ligands'],5,256)or len(self.d)!=card['donors']:raise ValueError('Invalid library')
  for k in PACK_KEYS:self.vocab[k]=csr_matrix((z[k],z['j'],z['i']),shape=tuple(z['shape']))
  for k in ('rates','support'):self.vocab[k]=z[k]
  self.bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
  if device=='cuda':
   self.gfp=torch.tensor(np.asarray(self.fp),device=device)
   self.gpop=torch.tensor(self.pop,dtype=torch.float32,device=device)
  self.card=card
 @torch.inference_mode()
 def search(self,query):
  if query.shape!=(1,5,256)or query.dtype!=np.uint8:raise ValueError('Expected five packed fingerprints')
  if self.device=='cuda':
   q=torch.tensor(query,device=self.device)
   count=torch.tensor(self.bits[query].sum(2),device=self.device,dtype=torch.float32)
   slices=[]
   for j in range(0,len(self.fp),32768):
    z=self.gfp[j:j+32768]&q
    z=z-((z>>1)&0x55)
    z=(z&0x33)+((z>>2)&0x33)
    ab=((z+(z>>4))&15).sum(2,dtype=torch.float32)
    slices.append(ab/(count+self.gpop[j:j+32768]-ab).clamp_min(1))
   sim=torch.cat(slices)
  else:
   count=self.bits[query].sum(2).astype('f')
   sim=np.empty((len(self.fp),5),'f')
   for j in range(0,len(self.fp),4096):
    ab=self.bits[self.fp[j:j+4096]&query].sum(2).astype('f')
    sim[j:j+4096]=ab/(count+self.pop[j:j+4096].astype('f')-ab).clip(1)
   sim=torch.from_numpy(sim)
  total=sim[:,0].clone()
  for j in range(1,5):total.add_(sim[:,j])
  avg=total*.20
  # Select the same 192-wide prefix as the original exhaustive GPU search.
  # Exact ties are shared using PyTorch device order. Log rank ties separately.
  value,idx=avg.topk(192)
  order=idx[:128].cpu().numpy()
  v=sim[idx[:128]].cpu().numpy().astype('f2').astype('f')
  near=(.45*v[:,0]+.30*v.max(1)+.25*v.mean(1)).astype('f2')
  return dict(index=order[None,:].astype('i4'),sim=value[:128].cpu().numpy()[None,:].astype('f2'),focus=near[None,:])
 def features(self,query):
  z=self.search(query);idx,x=aggregate(self.vocab,z)
  return self.d[idx],x
def history(m):
 z=read(bank_paths()[0],'lig','target','label','donors','acc')
 assert np.array_equal(m.acc,z['acc'])
 index=axis()['legacy_to_row'][z['donors']][z['target']];n=len(m.acc)
 assert (index>=0).all()
 def support(y):
  use=z['label']==y
  unique=np.unique(z['lig'][use].astype('i8')*n+index[use])
  return np.bincount(unique%n,minlength=n).astype('i4')
 return dict(act=support(1),weak=support(0)),dict(y=z['label'],q=z['lig'],t=z['target'])
DISPATCH='6fde10b96d2fdd3ee1ab00012dd6b6b7099f5959d885a93e1da5bc4aaf809c57'
def dispatch_table():
 p=Path(__file__).with_name('dispatch_18.json')
 if sha(p)!=DISPATCH:raise ValueError('Wrong routing parameters')
 book=load(p)
 if book['protocol']['source']['switch18.py']!=sha(Path(switch.__file__)):raise ValueError('Incompatible ordering implementation')
 # Four distinct optimized portfolios. The other two search objectives
 # selected exact aliases. Keep their identities in the trial ledger.
 selected=('breadth','portfolio','discovery','preserve')
 out={'switch_'+k:('rank',book['settings'][k])for k in selected}
 for k in ('transfer_selective','strong_chemistry','sign_chemistry','wide_transfer'):
  out[k]=('rank',switch.REFERENCE[k])
 for k in ('joint_evidence','transfer_selective','wide_transfer'):
  out['protect_'+k]=('keep',switch.REFERENCE[k])
 for k in ('portfolio','discovery','breadth'):out['protect_'+k]=('keep',book['settings'][k])
 return out
class Calibration:
 def __init__(self,device='cpu',policy='union_chosen',folder=BASE/'seats'):
  self.policy=policy;self.device=device;self.folder=Path(folder)
  self.dispatch=dispatch_table()
  if policy not in {*self.dispatch,*POLICY,*('union_'+k for k in POLICY if k!='reorder'),'direct_union','direct_weak','union_tail3','union_tail1','chemical_tail3','chemical_sharp','chemical_combined','receiver','direct_only','preserve_full_high_both','cap3','tail3'}:raise ValueError('Unknown admission procedure '+policy)
  bank,presence,reference=bank_paths()
  self.model=Receiver(bank,D/'molecule.npy',device=device)
  self.exposure=Exposure(self.model,presence)
  self.reference=Reference(self.model,reference)
  self.chem=Evidence(BUILD,device)
  self.lookup=relations(self.model)
  self.support,self.train=history(self.model)
  if not np.array_equal(self.chem.d,np.flatnonzero(self.model.group==2)):raise ValueError('Donors not aligned')
  self.heads=[load_models(side,5,self.folder)for side in (0,1,2)]
  self.sources={k:sha(self.folder/k/'all/model.json')for k in ('direct','held','union')}
  self.sources['evidence']=sha(BUILD/'materials.json')
  self.sources['guard']=GUARD
  self.sources['dispatch']=DISPATCH
  self.sources['code']={n:sha(Path(__file__).with_name(n+'.py'))for n in ('proteome_service18','interfit18','interleave18','known18','seats18','pathvotes18','switch18')}
 @torch.inference_mode()
 def infer(self,packed,projected):
  ids,v=self.chem.features(packed)
  s,x,names,orders=values(self.model,self.exposure,self.lookup,projected,ids,v)
  labels=s.cpu().numpy().astype('i4');xi=x.clamp(-1024,1024).half().cpu().numpy()
  bank=known_bank(dict(columns=names,x=xi,ids=labels),ids,v)
  a=predict_models(self.heads[:2],xi,names)
  more=union_scores(self.heads,bank,bank['names'],np.array([True]))
  h,w=admission_probability(a)
  streams=labels.reshape(1,2,PREFIX)
  paths={k:decide(h,w,streams,parameters)for k,parameters in POLICY.items()}
  extras,b,c=merge_streams(streams,a,bank,more,paths['chosen'])
  options={**paths,**extras,**{k:y.cpu().numpy()for k,y in orders.items()}}
  for key,(method,hyp) in self.dispatch.items():
   args=(b,c,options['chemical_sharp'],options['chemical_combined'],hyp)
   if method=='keep':
    options[key]=switch.rerank_only(options['preserve_full_high_both'],*args,self.model.group==2)
   else:options[key]=switch.predict(*args)
  if self.policy not in options:raise ValueError('Unknown admission procedure '+self.policy)
  answers=options[self.policy][0].astype('i4')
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
  extras=dict(direct_list=streams[0,0],transfer_list=streams[0,1],analogue=ids[0,v[0,:,0]>0],learned_direct=b[0,0])
  receipt=dict(selected=self.policy,decisions={k:y[0].tolist()for k,y in options.items()if k in ('receiver','direct_only','preserve_full_high_both','chosen','union_chosen','switch_breadth','switch_portfolio','protect_joint_evidence','strong_chemistry',self.policy)})
  return answers,scores,extras,receipt
if __name__=='__main__':pack()
