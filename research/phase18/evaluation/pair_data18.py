"""Feature projection for candidate-to-candidate evidence and co-reporting.

Only the original twelve direct and twelve transfer nominees have all
receptor and chemical fields. The wider union remains available at decision
time. The computation is per query, including the row- and column-wise
comparisons of links between candidates.
"""
from set_data18 import *
PAIRS=INPUT.parent/'direct_pairs'
PDEST=SAVE.parent/'pairmodel'
PROJECTION='0da9e8300d3d68e784b063e0b832eba1bcb88675f303ab53e4614f4c156547ac'
KEEP=('rank','domain','prior_coverage','exposure','molecular_function','standard','standard_gap','response',
      'response_gap','transported','local','active','residual','within','within_gap','assigned','prior',
      'prior_rank','nearest_chemical','concentration_chemical','nearest_profile','corrected_allocation',
      'corrected_exposure','path_strength','path_mass_active','path_mass_potency','smooth_mass_max',
      'top_similarity','focus_similarity','analogue_share','direct_strength','recipient_strength')
CHEM=('chem_path_usual','chem_path_peak','chem_path_effective_count','chem_path_active','chem_path_peak_active',
      'chem_path_exact','chem_path_potency','chem_path_support','chem_path_agreement','chem_sharp_rank',
      'chem_overlap_rank','chem_anchor')
FREQ=.045
def relations():
 f=HERE/'pair_projection.json'
 assert sha(f)==PROJECTION
 receipt=load(f)
 p=PAIRS/'relations.npz'
 assert sha(p)==receipt['sha']and receipt['projection']==CERT
 bank=read(p)
 assert str(bank['axis'])==AXIS and str(bank['projection'])==CERT
 assert list(bank['columns'])==receipt['columns']and len(bank['key'])==receipt['members']
 assert np.all(np.diff(bank['key'])>0)
 return bank

def compact(meta,name,limit=0):
 x=rows(meta,name,limit,name in HELD)
 keep=KEEP+CHEM
 ix=[x['names'].index(k)for k in keep]
 n=len(x['ids'])
 out=np.empty((n,24,len(ix)),'f2')
 for j in range(0,n,2048):
  q=slice(j,j+2048);out[q]=np.take(x['x'][q,:24],ix,axis=2)
 x['x']=out
 x['names']=keep
 if 'label' in x:
  x['label']=np.ascontiguousarray(x['label'][:,:24])
  assert x['label'].min()>=-1
 return x

def pairs(x,s,bank,use):
 ids=x['ids'][s]
 n=len(ids)
 d=ids[:,:12].astype('i4');u=ids[:,12:24].astype('i4')
 raw=x['x'][s].astype('f')
 assert np.isfinite(raw).all()
 pair=[]
 def push(a,k):pair.append((a,k))
 if use:
  code=d[:,:,None]*20429+u[:,None,:]
  index=np.searchsorted(bank['key'],code)
  same(bank['key'][index],code)
  res=bank['relations'][index].astype('f')
  push(res,list(bank['columns']))
  lens=[0,1,2,3,4,5,6,9,12]
  links=np.take(res,lens,axis=3)
  keys=[bank['columns'][j]for j in lens]
  for axis,name in [(1,'by_recipient'),(2,'by_direct')]:
   best=links.max(axis,keepdims=True)
   mean=links.mean(axis,keepdims=True)
   push(best,[name+'_'+k for k in keys])
   push(links-mean,[name+'_centered_'+k for k in keys])
  # Preserve absolute direct neighbors as well as relative support.
  anchored=links/np.sqrt(np.arange(1,13,dtype='f'))[None,:,None,None]
  push(anchored.max(1,keepdims=True),['anchor_'+k for k in keys])
 push(raw[:,:12,None],['direct_'+k for k in x['names']])
 push(raw[:,None,12:,:len(KEEP)],['transfer_'+k for k in KEEP])
 prior=x['prior'][s,:24].astype('f')
 push(prior[:,:12,None,None],['chemical_position'])
 return pair

def flatten(parts,sel=None):
 n=parts[-1][0].shape[0];cols=[]
 for _,names in parts:cols.extend(names)
 assert len(cols)==len(set(cols))
 if sel is None:
  arr=np.empty((n,12,12,len(cols)),'f')
 else:arr=np.empty((len(sel[0]),len(cols)),'f')
 left=0
 for val,names in parts:
  c=len(names)
  assert val.shape[-1]==c and val.shape[0]==n
  a=np.broadcast_to(val,(n,12,12,c))
  arr[...,left:left+c]=a if sel is None else a[sel]
  left+=c
 return arr.reshape(-1,len(cols)),cols

def collect(panels,fold,bank,use,seed):
 check_roles(*panels)
 train=[np.flatnonzero(x['fold']!=fold) for x in panels]
 held=[np.flatnonzero(x['fold']==fold) for x in panels]
 tr=np.concatenate([x['component'][idx]for x,idx in zip(panels,train)])
 te=np.concatenate([x['component'][idx]for x,idx in zip(panels,held)])
 assert len(tr)and not np.intersect1d(tr,te).size
 counts=[];blocks=[];total=0;numcols=0;labels=None
 rng=np.random.default_rng(seed)
 for name,x,ix in zip(HELD,panels,train):
  reported=both=sampled=0
  for k in range(0,len(ix),1024):
   rows0=ix[k:k+1024]
   truth=x['label'][rows0]
   d=truth[:,:12,None];u=truth[:,None,12:]
   observed=(d>=0)&(u>=0);active=(d==1)&(u==1)
   take=np.nonzero(observed|(rng.random(observed.shape)<FREQ))
   parts=pairs(x,rows0,bank,use)
   feat,names=flatten(parts,take)
   if labels is None:labels=names
   assert labels==names and np.isfinite(feat).all()
   q,i,j=take
   blocks.append((feat.astype('f2'),observed[take],active[take],d[q,i,0],u[q,0,j],x['weight'][rows0][q]))
   reported+=int(observed.sum());both+=int(active.sum());sampled+=len(q);total+=len(q)
   del parts,feat
  counts.append(dict(name=name,total=len(ix),veto=len(x['ids'])-len(ix),both_measured=reported,both_active=both,
      measured_train_hash=stamp(ix.astype('i4')),sample=sampled))
  log('coassays',counts[-1])
 items=[np.concatenate(z)for z in zip(*blocks)]
 assert len(items[0])==total
 return items,labels,counts

