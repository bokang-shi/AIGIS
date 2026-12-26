"""Dated, molecule-independent cross-target relationships and auditable query views."""
from paths18 import *
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from functools import lru_cache
from types import SimpleNamespace
import torch,gc
from torch.nn import functional as TF
BASE=R if LOCAL else R/'workstation'
N=20429
REV='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
POOL='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
OLDVEC='72fb177ccad65a552bb91996e8cccab99d73dd69483cf1698e3894507ec6dbad'
LANGUAGE='47db9ba7b56444138754f18e8b6c28e0da475e8bd240b04778aaf0a15bb4211d'
DATES=["2010_01","2012_01","2014_01","2015_12","2017_12","2019_11","2021_04","2023_05"]
ARMS=('offaxis','supported_late')
CHANNELS=('sequence','family','function','path','context','composite','local','adjusted')
G=len(CHANNELS)
@lru_cache(None)
def pins():return load(Path(__file__).with_name('horizon_sources18.json'))
def manifest(k):
 j=BASE/'publication/journal'/(k+'.json')
 assert sha(j)==pins()[k]
 return load(j)
def asset(k,suffix,*cols):
 ref=manifest(k)
 [(rel,digest)]=[(i,h)for i,h in ref['files'].items()if i.endswith(suffix)]
 f=BASE/rel.replace(chr(92),'/')
 assert sha(f)==digest
 return read(f,*cols)
def features(date,meta,risk,live):
 key='time_feature_'+date
 ref=BASE/'publication/journal'/(key+'.json')
 assert sha(ref)==meta['timeline']==load(Path(__file__).with_name('time_inputs18.json'))[date]
 [(f,h)]=load(ref)['files'].items();path=BASE/f.replace(chr(92),'/')
 assert sha(path)==h
 # Retrieve only the predictors. In particular do not read the event,
 # imputation or activity labels carried by the separate timeline task.
 z=read(path,'x','features','covered','risk','axis')
 assert str(z['axis'])==REV and np.array_equal(z['risk'],risk)and np.array_equal(z['covered'],live)
 take=np.array([not str(k).startswith('link_')for k in z['features']])
 keep=live&risk;x=z['x'][:,take]
 a=np.zeros_like(x,dtype='f')
 for j in range(0,x.shape[1],18):
  sl=slice(j,j+18)
  a[keep,sl]=2*(rankdata(x[keep,sl],axis=0)-.5)/keep.sum()-1.
 assert a.shape==(N,179)and np.isfinite(a).all()
 return np.column_stack((a[risk],live[risk])).astype('f')
@lru_cache(None)
def mmap(p,k):
 assert sha(p)==k,p
 return np.load(p,mmap_mode='r',allow_pickle=False)
def build(date,dev='cuda'):
 key='horizon_historical_'+date;ref=manifest(key)
 assert ref['panel']==POOL and ref['date']==date
 bank=asset(key,'early.npz','risk','target','axis','donors')
 tags=asset(key,'profile.npz')
 assert str(bank['axis'])==str(tags['axis'])==REV
 risk=bank['risk'];live=tags['present'];train=~risk
 donors=np.flatnonzero(train);targets=np.flatnonzero(risk)
 assert np.array_equal(donors,np.unique(bank['target']))
 assert len(targets)==N-len(donors)>18800
 mode=lambda x:torch.as_tensor(x,device=dev)
 src=mode(donors);dst=mode(targets)
 profile=mode(features(date,ref,risk,live))
 esm=mode(np.array(mmap(A/'full/esm.npy',LANGUAGE)))
 assert esm.shape==(N,3,1280)
 keep=mode(live)[:,None];allowed=mode(live&train)
 out=torch.zeros((G,len(donors),len(targets)),dtype=torch.float16,device=dev)
 # Source normalisation uses only prior measured and exactly aligned sequences.
 # Mask receiver and donor vectors when historical accessions did not match.
 seq=0.
 for j,w in ((0,.2),(1,.35),(2,.45)):
  x=esm[:,j].float()
  u=x[allowed]
  z=TF.normalize(((x-u.mean(0))/u.std(0).clamp_min(.04)).clip(-6.,6.),dim=1)*keep
  seq=seq+w*(z[src].half()@z[dst].half().T).float()
 del esm,x,u
 seq.clamp_(0.,1.);out[0]=seq
 ptr=tags['pointer'];col=tags['column'];group=tags['groups'];names=tags['names']
 assert tuple(names)==('go_F','go_P','go_C','family','structural','path','keywords','category')
 mat=csr_matrix((np.ones(len(col),'f'),col,ptr),shape=(N,len(group)))
 assert mat[~live].nnz==0
 def kernel(keys):
  a=mat[:,np.isin(names[group],keys)]
  f=np.log1p(live.sum()/(4.+a.getnnz(0)))**.72
  a.data*=f[a.indices].astype('f')
  a=a.multiply(1./np.sqrt(a.multiply(a).sum(1).A).clip(1.e-6)).tocsr()
  k=(a[donors]@a[targets].T).toarray().astype('f',copy=False)
  return mode(k).clip(0.,1.)
 out[1]=.73*kernel(['family'])+.27*kernel(['structural'])
 out[2]=kernel(['go_F','category'])
 out[3]=kernel(['go_P','path'])
 out[4]=.49*kernel(['keywords'])+.51*kernel(['go_C'])
 mix=seq*.32
 for j,w in ((1,.29),(2,.20),(3,.12),(4,.07)):mix.add_(out[j],alpha=w)
 out[5]=mix
 out[6]=torch.maximum(mix**3,.56*seq**4+.44*out[1].float()**4)
 out[7]=mix/((.013+mix.mean(0,True))*(.013+mix.mean(1,True))).sqrt()*.023
 assert torch.isfinite(out).all()and (out>=0).all()
 prior=out.mean(1,dtype=torch.float32)
 peak=out.amax(1).float()
 coverage=out.gt(.10).sum(1).float().log1p()/5.
 static=torch.cat([prior.mul(64.).log1p(),peak,coverage],0).T.contiguous()
 # Standardise the query projection on all earlier measured molecules,
 # never on the batch or on the later test cohort.
 smiles=mmap(D/'molecule.npy',OLDVEC)
 s1=torch.zeros(384,device=dev);s2=torch.zeros_like(s1);n=len(bank['donors'])
 for j in range(0,n,8192):
  r=mode(smiles[bank['donors'][j:j+8192]]).float()
  s1+=r.sum(0);s2+=(r*r).sum(0)
 mu=s1/n;scale=(s2/n-mu.square()).clip(min=.035**2).sqrt()
 keyloc=np.full(N,-1,'i4');keyloc[donors]=np.arange(len(donors))
 rev=np.full(N,-1,'i4');rev[targets]=np.arange(len(targets))
 stamp('graph',date,'sources',len(src),'risk',len(dst),'profiled',int(live[risk].sum()))
 return SimpleNamespace(date=date,edges=out,mean=prior,static=static,metadata=profile,
   molmean=mu,molsd=scale,donor=src,target=dst,keyloc=keyloc,rev=rev,
   available=mode(live[targets]),risk=risk,dev=dev)
def prep(graph,x,ids,latent):
 # Can be invoked independently of all materialised query sets.
 assert np.isfinite(x).all()and np.isfinite(latent).all()
 col=graph.keyloc[ids];assert col.min()>=0 and ids.min()>=0 and ids.shape[1]==64
 assert x.shape[2]==25
 to=lambda v:torch.as_tensor(v,device=graph.dev)
 v=to(x).float()
 # Rescale bounded physical quantities by fixed units.
 a=v.clone()
 a[:,:,:3]/=8.
 a[:,:,15]/=5.
 a[:,:,20]/=.15
 a[:,:,21]/=6.
 a[:,:,23]/=3.
 b=((to(latent).float()-graph.molmean)/graph.molsd).clip(-5.,5.)
 assert torch.isfinite(b).all()and torch.isfinite(a).all()
 return dict(x=a,ids=to(col).long(),molecule=b)
def queries(graph,arm=None,novel=True):
 date=graph.date;hist=date!=DATES[-1]
 assert arm is None if hist else arm in ARMS
 key='horizon_support_'+(date if hist else arm);ref=manifest(key)['meta']
 assert ref['geometry']==pins()['horizon_historical_'+date]and ref['dense']==OLDVEC
 z=asset(key,'molecular.npz' if hist else arm+'.npz')
 if hist:
  t=asset('horizon_historical_'+date,'episodes.npz','queries','novel','pair','receptor','sign','papers')
  assert np.array_equal(z['origin'],t['queries'])
  idx=np.flatnonzero(t['novel'])if novel else np.arange(len(t['queries']))
  latent=mmap(D/'molecule.npy',OLDVEC)[z['origin'][idx]]
 else:
  f=I/'evaluation'/(arm+'_features.npz')
  assert sha(f)==ref['vector']
  latent=read(f,'molecule')['molecule'];idx=np.arange(len(latent))
  assert np.array_equal(z['origin'],idx)
 batch=prep(graph,z['x'][idx],z['ids'][idx],latent)
 if hist:
  b=np.full(len(t['queries']),-1,'i4');b[idx]=np.arange(len(idx))
  use=graph.risk[t['receptor']]
  i=b[t['pair'][use]];j=graph.rev[t['receptor'][use]];y=t['sign'][use]
  assert (i>=0).all()and(j>=0).all()
  order=np.lexsort((j,i));i=i[order];j=j[order];y=y[order]
  sz=np.bincount(i,minlength=len(idx));width=sz.max()
  sl=np.arange(len(i))-(np.cumsum(sz)-sz)[i]
  def scatter(x,pad=-1):
   v=np.full((len(idx),width),pad,x.dtype);v[i,sl]=x
   return torch.as_tensor(v,device=graph.dev)
  # Downweight very common receptors and large paper cohorts, with
  # molecule-level normalisation for dense molecular response panels.
  number=np.bincount(j)
  pair_docs=t['papers'];total=np.bincount(pair_docs[:,1])
  counts=np.zeros(len(t['queries']),'i4')
  np.maximum.at(counts,pair_docs[:,0],total[pair_docs[:,1]])
  strength=1./((number[j]+2.)**.36*(5.+counts[idx[i]])**.20)
  weight=np.clip(strength/strength.mean(),.20,5.).astype('f')
  batch.update(rec=scatter(j).long(),sign=scatter(y).float(),weight=scatter(weight,0.))
 return batch,idx,z['origin'][idx]

