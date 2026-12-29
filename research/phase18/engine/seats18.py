"""Two ordered lists for competition between supported and unsupported proteins.

Apply to every reviewed-human row before taking either prefix. For a live
query the inputs are five fingerprints, a projected molecule and frozen
training-only donor scores. No query labels or benchmark IDs are required.
"""
from ballots18 import *
from receiver_scores import Receiver,channels,rebalance,raw_queries
from prior18 import Exposure
from protected18 import protected,adjust
from pred18 import metrics
import torch

PREFIX=12
def dated_bundle(fit):
 if SCOPE!='publication':raise ValueError('Publication-vetoed bank required')
 if LOCAL:folder=A/'date'
 else:folder=I/'registry/date'
 return tuple(folder/k/(fit+'.npz')for k in ('deploy','presence','reference'))
def dated_receiver(fit,dev='cuda'):
 bank,exposure,_=dated_bundle(fit)
 m=Receiver(bank,D/'molecule.npy',device=dev)
 assert np.array_equal(m.acc,axis()['acc'])and m.fit==fit
 return m,Exposure(m,exposure)
def match(p,m,bank):
 # Verify the complete donor-event multiset and both axes. Identifiers are
 # checked for reproducibility only and are never a training feature.
 data=read(bank,'lig','donors','target','label','library','acc')
 assert np.array_equal(data['acc'],axis()['acc'])and np.array_equal(data['library'],m.library)
 ligand=m.library[data['lig']]
 target=data['donors'][data['target']]
 s=read(B/'study.npz','i','t','y','doc')
 rs=p['tr'];x=s['i'][rs];t=s['t'][rs];y=s['y'][rs]
 d=read(I/'evaluation/publication_guard18.npz','conservative_keep17','doc_index')
 assert not np.isin(s['doc'][rs],d['doc_index']).any()
 if p['name'] in HELD:
  _,sp=split(p['name'])
  original=sp['tr'];keep=original[d['conservative_keep17'][original]]
  # The historical formulation included nonreviewed training donors.
  # They can mediate a path but cannot become a human-axis candidate.
  if len(ligand)>len(x):
   x=s['i'][keep];t=s['t'][keep];y=s['y'][keep]
  assert not np.isin(ligand,p['ix']).any()
 if p['name']!='supported_late':assert not np.intersect1d(axis()['legacy_seq_group'][target],axis()['seq_group'][p['hold']]).size
 def code(i,t,y):return np.sort((i.astype('i8')*2637+t)*2+y)
 assert np.array_equal(code(x,t,y),code(ligand,target,data['label']))
 assert np.array_equal(np.flatnonzero(m.group==2),np.unique(p['target']))
 return dict(events=len(x),reviewed=len(rs),bank=m.fingerprint,extra_nonreviewed=int((axis()['legacy_to_row'][target]<0).sum()))
def raw_test(p):
 if 'packed' not in p:return raw_queries(p)
 f=I/'evaluation'/(p['name']+'_features.npz')
 z=read(f,'molecule','panel_sha256');assert str(z['panel_sha256'])==sha(I/'evaluation'/(p['name']+'.npz'))
 return z['molecule'][p.get('query_origin',slice(None))]
def gather(z,x):return z.gather(1,x)
def mask_prefix(score,mask,k):
 return score.masked_fill(~mask[None,:],-torch.inf).topk(k,dim=1).indices
def cap_merge(base,group,direct,limit=3):
 # Retain the first 'limit' unsupported positions in the original order;
 # refill later unsupported positions from the next available direct rank.
 held=group[base]!=2
 use=held & (held.cumsum(1)<=limit)
 rr=(~use).cumsum(1)-1
 return torch.where(use,base,direct.gather(1,rr.clamp_min(0)))
def relations(m):
 l=np.full(2637,-1,'i4');l[m.donors]=np.arange(len(m.donors))
 ref=np.full(m.n,-1,'i4');ok=m.legacy>=0;ref[ok]=l[m.legacy[ok]]
 assert (ref[m.group==2]>=0).all()
 return m.tensor(ref,torch.long)
@torch.inference_mode()
def values(m,history,lookup,raw,cid,cv,include_tests=True):
 e,knn=channels(m,raw)
 a=adjust(m,history,e,'full_high_both')
 # Competition starts with separate prefixes. Retain the original template's
 # across-group order for the protected comparator and the baseline winner.
 base=m.ranked(e,160)[0][:,:10]
 guard=protected(m,a,160)[0][:,:10]
 U=m.g!=2;D0=~U;k=PREFIX
 slot=rebalance(a['template'],a['within'],m.parts)
 direct=mask_prefix(e['within'],D0,k)
 transfer=mask_prefix(slot,U,k)
 ids=torch.cat([direct,transfer],dim=1)
 width=ids.shape[1];n=len(raw)
 # Candidate features do not include target ID, sequence index, fixed-axis
 # membership, study ID, training split, eligibility panel or endpoint label.
 features={}
 def reg(key,x):
  if not torch.is_tensor(x):x=m.tensor(x)
  if x.ndim==1:x=x[:,None]
  if x.shape[1]==1:x=x.expand(n,width)
  assert x.shape==(n,width), (key,x.shape)
  features[key]=x.float()
 reg('rank',torch.arange(1,k+1,device=m.device)[None,:].repeat(n,2))
 reg('domain',m.g[ids]==1)
 reg('observations',m.tensor(np.log1p(m.observations))[ids])
 reg('prior_coverage',history.q['coverage'][ids]);reg('exposure',history.q['full'][ids])
 reg('early_exposure',history.q['early'][ids]);reg('molecular_function',history.q['annotations'][ids])
 for name in ('field','standard','response','transported','local','excess','observed','active','residual','within','template','assigned','prior'):
  v=gather(e[name],ids);reg(name,v)
  if name in ('standard','within','assigned','excess','active','response'):
   gap=v.view(n,2,k);diff=gap-gap[:,:,:1]
   reg(name+'_gap',diff.reshape(n,width))
   if name in ('standard','within','assigned'):
    reg(name+'_span',(gap[:,:,[0]]-gap[:,:,[9]]).expand(n,2,k).reshape(n,width))
    reg(name+'_versus',v-gap[:,:,0].flip(1).repeat_interleave(k,dim=1))
 reg('prior_slot',gather(slot,ids));reg('prior_rank',gather(a['within'],ids))
 for key in ('chemical','profile','response'):
  z=m.tensor(knn[key]);reg('nearest_'+key,z[:,0]);reg('concentration_'+key,z[:,0]-z[:,-1])
 for key,z in [('unconditional',base),('corrected',guard)]:
  reg(key+'_allocation',(m.g[z]!=2).sum(1))
  reg(key+'_exposure',(z[:,:,None]==ids[:,None,:]).float().mul(1./torch.arange(1,11,device=m.device)[None,:,None]).sum(1))
 # Apply exactly the same observed-ligand vote channels to supported receptors
 # and to their unsupported recipients through an explicit donor projection.
 b=m.tensor(cid,torch.long);v=m.tensor(cv);d=lookup[b]
 if not (d[v[:,:,0]>0]>=0).all():raise ValueError('Evidence outside the fitted reference')
 weights=m.W[ids[:,:,None],d[:,None,:].clamp_min(0)]
 weights=torch.where(D0[ids,None],(ids[:,:,None]==b[:,None,:]).float(),weights)
 weights=weights*(v[:,None,:,0]>0).float()
 reg('path_strength',weights.sum(2));reg('path_peak',weights.amax(2))
 for j,key in enumerate(('path_mass','smooth_mass','specific_mass')):
  mass=weights*v[:,None,:,j].square()
  norm=mass.sum(2);reg(key,norm)
  reg(key+'_max',mass.amax(2))
  for label,col in [('active',(4,6,5)[j]),('potency',10),('reliable',16)]:
   ratio=(mass*v[:,None,:,col]).sum(2)/norm.clamp_min(1.e-7)
   reg(key+'_'+label,ratio)
 reg('top_similarity',v[:,0,13]);reg('focus_similarity',v[:,0,14]);reg('analogue_share',v[:,0,15])
 reg('analogue_variety',(v[:,:,0]>0).sum(1))
 # Relative confidence of the strongest direct evidence versus transfer.
 highest=features['path_mass'].reshape(n,2,k).amax(2)
 reg('direct_strength',highest[:,0]);reg('recipient_strength',highest[:,1])
 z=torch.stack(list(features.values()),2).float()
 if not torch.isfinite(z).all():raise ValueError('Nonfinite feature')
 # A policy can combine the two lists but may not insert other candidates.
 baseline=dict(direct_only=direct[:,:10],receiver=base,preserve_full_high_both=guard,cap3=cap_merge(guard,m.g,direct,3),
               tail3=torch.cat([direct[:,:7],transfer[:,:3]],1))
 return ids,z,list(features),baseline

def prep(name,dev='cuda',batch=48,pilot=False):
 p=challenge(name)
 k0=tags(p);label='seats_'+name;fit=role(name);c=read_chem(p);bank,prior,ref=dated_bundle(fit)
 m,v=dated_receiver(fit,dev)
 check=match(p,m,bank);raw=raw_test(p)
 t0=time.time()
 spec=dict(**k0,batch=batch,code=sha(Path(__file__)),check=check,prior=v.sha,chemistry=sha(O/'admission'/('chem_'+name+'.npz')))
 if not pilot and (J/(label+'.json')).is_file():
  assert verified(label)['spec']==spec;return
 folder=O/'seats'/name
 stamp('calibration bank',spec)
 parts=[]
 for start in range(0,len(raw),batch*40):
  f=folder/(f'p{start:06d}.npz');receipt=f.with_suffix('.json')
  parts.extend([f,receipt])
  if not pilot and f.exists() and receipt.exists():
   info=load(receipt)
   if info['spec']==spec and info['hash']==sha(f):continue
  buff={}
  for j in range(start,min(len(raw),start+batch*40),batch):
   sl=slice(j,j+batch)
   ids,x,names,order=values(m,v,relations(m),raw[sl],c['ids'][sl],c['features'][sl])
   if j==0:
    assert not (torch.diff(ids.sort(1).values,dim=1)==0).any()
    stamp('features',x.shape,'seconds',round(time.time()-t0,2))
    if pilot:return
   buff.setdefault('x',[]).append(x.clamp(-1024,1024).half().cpu().numpy())
   for k,y in dict(ids=ids,**order).items():buff.setdefault(k,[]).append(y.cpu().numpy().astype('i2'))
  save(f,**{k:np.concatenate(vv)for k,vv in buff.items()},columns=np.asarray(names))
  write(receipt,dict(spec=spec,hash=sha(f),start=start))
  stamp(name,start,round(time.time()-t0,1))
 done(label,parts,spec=spec,seconds=time.time()-t0)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('names',nargs='*')
 args=ap.parse_args();torch.set_num_threads(TH);torch.set_float32_matmul_precision('highest')
 for k in args.names or PANELS:prep(k,pilot=args.pilot)
