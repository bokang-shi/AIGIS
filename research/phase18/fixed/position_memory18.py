"""Ten-view donor retrieval and the frozen false-positive tradeoffs.

This supplemental view uses approved donor responses only within the outer
calibration's training groups. Exact fingerprint collisions with these donors
are disallowed. The stored historical posting vocabulary is immutable. A new
unindexed environment cannot add a vote and still contributes to the
denominator. No query batch statistics or later labels are estimated here.
"""
from bench import *
from scipy import sparse
from types import SimpleNamespace
import position_columns18 as fields
from aigis.phase17.memory import molecular_views
from aigis.phase17.ensemble import network
import torch,lightgbm as lgb,gc,math
from rank_functions18 import induced,MEMORY
from recognition18 import require
WEIGHTS='249a21d443aa9136847392fb82105bfff3ba51038b73ed796f4a948785a09ea7'
CODES='1e742ae9635c8b7899810a89c8668acda12bc8ea7e97043947b754f5265c532d'
ROLES=('active','weak','conditional','recorded');SEEDS=(53731,110047)
VIEWS=('common','chem','language','affinity','pharmacology','contrast','embedding')
NEIGHBORS=('multiview','select','common','chem','language','affinity','stereo','features','compound','blend')
KINDS=('stereo','features')
BLOCK=160
def definitions(folder):
 path=Path(folder)/'position18.npz'
 require(sha(path)==WEIGHTS and sha(Path(fields.__file__))==CODES,'memory head identity')
 manifest=json.loads(read(path,'manifest')['manifest'].item())
 require(manifest['scope']=='original_only'and manifest['source']==fields.SOURCES,'memory contract')
 require(tuple(manifest['inputs']['channels'])==NEIGHBORS,'memory source schema')
 return manifest
def models(folder,fold):
 path=Path(folder)/'position18.npz';out={}
 for seed in SEEDS:
  for role in ROLES:
   key=f'memory_full_{fold}_{seed}_{role}'
   q=read(path,key)[key].tobytes().decode('utf8')
   out[seed,role]=lgb.Booster(model_str=q)
 return out
def postings(folder,manifest):
 out={}
 for kind in KINDS:
  name=kind+'_postings.npz';file=Path(folder)/'rare'/name
  require(sha(file)==manifest['inputs'][name],'posting identity')
  a=read(file)
  require(len(a['length'])==658360 and np.all(np.diff(a['vocabulary'].astype('i8'))>0),'posting dimensions')
  out[kind]=a
 return out
def chemistry(smiles,fp,index):
 data=fields.extract(smiles,fp[:,0])
 out={}
 for kind,a in index.items():
  vocab=a['vocabulary'];codes=data[kind+'_id'];v=data[kind+'_tf']
  ids=np.searchsorted(vocab,codes).clip(max=len(vocab)-1)
  known=vocab[ids]==codes
  df=np.where(known,a['df'][ids],0)
  size=data[kind+'_length'];row=np.repeat(np.arange(len(smiles)),size)
  out[kind]=dict(ids=ids.astype('i4'),tf=v,df=df,known=known,row=row,size=size,ptr=np.r_[0,np.cumsum(size)])
 return out
def fingerprint(f,m):
 ids=f['ids'];row=f['row'];counts=f['tf'];df=f['df']
 factor=(1.+np.log(counts.astype('f')))*np.sqrt(np.minimum(9.,np.log(658361./(df+.5))))
 keep=(df<=16384)&f['known']
 n=len(f['size'])
 x=sparse.csr_matrix((factor[keep].astype('f'),(row[keep],ids[keep])),shape=(n,m))
 unindexed=~f['known']
 lengths=x.multiply(x).sum(1).A1
 if unindexed.any():
  lengths+=np.bincount(row[unindexed],weights=factor[unindexed]**2,minlength=n)
 den=np.sqrt(lengths).clip(1.e-7)
 return (sparse.diags(1./den)@x).tocsr()
def term_mass(f,a):
 df=a['df'];keys=f['ids'];n=len(f['size'])
 term=np.minimum(10.,np.log((658360+1.)/(df+.5)))
 v=term[keys]*(1.+.28*np.log(f['tf'].astype('f')))
 v*=(df[keys]>0)&(df[keys]<=2048)&f['known']
 v/=np.bincount(f['row'],weights=v,minlength=n)[f['row']].clip(1.e-7)
 q=sparse.csr_matrix((v.astype('f'),(f['row'],keys)),shape=(n,len(df)))
 q.eliminate_zeros()
 return q
def retrieve(f,a,cap,ref,packed):
 # The historical index has one posting per ligand and environment.
 # Accumulate float64 terms in float32 cells, as in rare_search18.
 depth=192;width=216
 n=len(f['size']);size=len(a['length']);length=a['length'].astype('d');mean=length.mean()
 term=f['ids'];counts=f['tf'];df=f['df'];ptr=f['ptr']
 labels=np.full((n,depth),-1,'i4');score=np.zeros((n,depth),'f');coverage=np.zeros_like(score)
 stats=np.zeros((n,6),'f');gain=np.zeros(size,'f');mass=np.zeros(size,'f')
 for i in range(n):
  full=seen=0.;used=0
  for j in range(ptr[i],ptr[i+1]):
   d=df[j]
   if d>cap:continue
   multiplier=min(10.,math.log((size+1.)/(float(d)+.5)))*(1.+.28*math.log(float(counts[j])))
   full+=multiplier
   if d==0:continue
   t=term[j];sl=slice(a['offset'][t],a['offset'][t+1]);h=a['ids'][sl]
   assert len(h)==d
   seen+=multiplier;used+=1
   adjust=.25+.75*length[h]/mean;tf=a['tf'][sl].astype('d')
   rarity=2.15*tf/(tf+1.15*adjust)
   gain[h]=gain[h].astype('d')+multiplier*rarity
   mass[h]=mass[h].astype('d')+multiplier
  candidates=np.flatnonzero(gain>0)
  stats[i]=full,seen,used,len(candidates),seen/max(full,1.e-7),ptr[i+1]-ptr[i]
  if len(candidates):
   quality=gain[candidates].astype('d')-candidates*1.e-14
   if len(candidates)>width:
    top=candidates[np.argpartition(quality,len(candidates)-width)[-width:]]
   else:top=candidates
   exact=(ref[top,0]==packed[i,0]).all(1)
   require(exact.sum()<=width-depth,'historical collision buffer exceeded')
   top=top[~exact]
   c=(gain[top].astype('d')/max(full,1.e-7)).astype('f')
   order=np.lexsort((top,-c))[:depth];keep=top[order]
   labels[i,:len(keep)]=keep;score[i,:len(keep)]=c[order]
   coverage[i,:len(keep)]=mass[keep].astype('d')/max(full,1.e-7)
   gain[candidates]=0.;mass[candidates]=0.
 return dict(ids=labels,score=score,coverage=coverage,stats=stats)
def encode(net,packed,graph,text):
 out=None
 for start in range(0,len(packed),BLOCK):
  end=min(start+BLOCK,len(packed));m=end-start
  arrays=[]
  for v in (packed,graph,text):
   raw=np.zeros((BLOCK,*v.shape[1:]),v.dtype);raw[:m]=v[start:end]
   arrays.append(raw)
  source=molecular_views(net,*arrays,'cpu',extra=True)
  if out is None:out={k:torch.empty((len(packed),v.shape[1]),dtype=torch.float32)for k,v in zip(VIEWS,source,strict=True)}
  for key,v in zip(VIEWS,source,strict=True):out[key][start:end]=v[:m]
 assert all(torch.isfinite(v).all()for v in out.values())
 return out
def evidence(terms,archive):
 return {k:fingerprint(terms[k],len(archive[k]['vocabulary']))for k in KINDS}
def channels(d,t,refs,sparse_refs):
 number=len(next(iter(d.values())))
 # Keep the dot-product path the same for a singleton or a multi-query batch.
 z={}
 for key,v in d.items():
  raw=torch.zeros((max(BLOCK,number),v.shape[1]),dtype=v.dtype)
  raw[:number]=v;z[key]=(raw@refs[key].T)[:number]
 for k,x in t.items():z[k]=torch.from_numpy((x@sparse_refs[k].T).toarray())
 z['multiview']=.38*z['common']+.35*z['chem']+.14*z['language']+.13*z['affinity']
 z['select']=.31*z['chem']+.28*z['pharmacology']+.16*z['contrast']+.12*z['language']+.13*z['embedding']
 z['compound']=.50*z['stereo']+.18*z['features']+.22*z['chem']+.10*z['language']
 z['blend']=.24*z['stereo']+.18*z['features']+.28*z['common']+.20*z['affinity']+.10*z['pharmacology']
 return {k:z[k]for k in NEIGHBORS}
def retrieval(d,t,refs,sparse_refs,fold):
 scores=channels(d,t,refs,sparse_refs)
 ids=[];similarity=[]
 for tag in NEIGHBORS:
  choices=[];values=[]
  for h in np.unique(fold):
   donors=np.flatnonzero(fold==h)
   v,q=scores[tag][:,donors].topk(64,dim=1)
   choices.append(donors[q.numpy()]);values.append(v.numpy())
  z=np.column_stack(choices);s=np.column_stack(values)
  position=np.argsort(-s,axis=1,kind='stable')[:,:64]
  ids.append(take(z,position));similarity.append(take(s,position))
 return np.stack(ids),np.stack(similarity)
def pair_table(x):
 out={k:v for k,v in x.items()if k not in ('orders','q','t')}
 out['flat']=x['q'].astype('i8')*TGT+x['t']
 assert np.all(np.diff(out['flat'])>0)
 return out
def compose(ordered,x,edits,rare,prior,t,s,labels,groups,eligible):
 slots=fields.enlarged(ordered['ids'],edits['panel'])
 layer=np.column_stack((ordered['src'],8*(slots[:,176:]>=0))).astype('i1')
 slots=fields.enlarged(slots,rare['panel'])
 layer=np.column_stack((layer,10*(slots[:,208:]>=0))).astype('i1')
 ids,mem,keys,attrs,tags=fields.chunk(t,s,NEIGHBORS,labels,groups,slots,eligible,False)
 np.testing.assert_array_equal(ids[:,:240],slots)
 source=np.column_stack((layer,11*(ids[:,240:]>=0))).astype('i1')
 validate(ids,eligible,pad=True)
 return dict(ids=ids,layer=source,mem=mem,keys=keys,attributes=attrs,memory_query=tags,
    x=x,columns=ordered['index'],edits=edits,rare=rare,prior=prior)
def predict(ctx,fits,names,threads):
 sample=fields.sample(ctx,np.arange(len(ctx['ids'])),None,None)
 i,j=np.where(ctx['ids']>=0)
 np.testing.assert_array_equal(i,sample['local']);np.testing.assert_array_equal(j,sample['j'])
 val={k:np.zeros(ctx['ids'].shape,'f')for k in ROLES}
 for start in range(0,len(i),18000):
  sl=slice(start,start+18000)
  x,tags=fields.make(ctx,sample,sl,'full')
  require(names==tags,'memory feature schema')
  for (seed,role),fit in fits.items():
   require(len(tags)==fit.num_feature(),'memory input width')
   prediction=fit.predict(x,raw_score=True,num_threads=threads)
   val[role][i[sl],j[sl]]+=prediction.astype('f')/len(SEEDS)
 assert all(np.isfinite(z).all()for z in val.values())
 return val
def exchange(ids,source,forecasts,review,eligible):
 scores=induced(forecasts);out={}
 for name,rule in MEMORY.items():
  order=rule.apply(ids,source,review,scores)
  validate(order,eligible)
  out[name]=order
 return out

def decode(v,k):
 return sparse.csr_matrix(tuple(v[k+'_'+key]for key in ('data','indices','indptr')),shape=tuple(v[k+'_shape']))
def encode_csr(v,k,mat):
 for key in ('data','indices','indptr'):v[k+'_'+key]=getattr(mat,key)
 v[k+'_shape']=np.asarray(mat.shape,'i4')
class Memory:
 """Donor-only memory layer for an upstream role-matched prediction."""
 def __init__(self,folder,*,directory,identity,weights,library,fold,threads=THREADS):
  self.threads=threads;self.fold=fold;self.archive=library
  card=Path(directory)/'memory.json'
  require(sha(card)==identity,'supplemental roster receipt')
  cfg=json.loads(card.read_text());manifest=definitions(folder)
  require(cfg['weights']==WEIGHTS and sha(weights)==manifest['inputs']['weights'],'frozen donor encoder')
  require(cfg['columns']==CODES and cfg['code']==sha(Path(__file__)),'supplemental implementation')
  require(cfg['fold']==fold and cfg['held_rows']==0 and cfg['scope']=='original_only','calibration groups')
  self.models=models(folder,fold);self.names=manifest['columns']
  donor=Path(directory)/'donors.npz'
  require(sha(donor)==cfg['files'][donor.name],'supplemental corpus')
  v=read(donor)
  self.groups=v['group'];self.source=v['fold'];self.eligible=v['eligible'];self.index=v['index']
  require(not np.any(self.source==fold)and len(np.unique(self.source))==3,'donor exclusions')
  require(len(self.index)==cfg['n'] and self.eligible.shape==(TGT,)and self.eligible.sum()==2117,'size check')
  self.collisions=set(map(bytes,v['screen']))
  self.refs={name:torch.from_numpy(v[name])for name in VIEWS}
  self.sparse={kind:decode(v,kind)for kind in KINDS}
  self.responses=[decode(v,name)for name in ('active','weak')]
  for values in [*self.refs.values(),*self.sparse.values(),*self.responses]:require(values.shape[0]==len(self.index),'row identity')
  self.net=network(weights,'cpu')
  self.indexed=postings(folder,manifest)
  self.profile={key:fields.prototypes(a,library.chem)for key,a in self.indexed.items()}
 def donors(self,terms,fp,graph,text):
  if any(bytes(row)in self.collisions for row in fp[:,0]):raise ValueError('molecule is already in the development memory')
  dense=encode(self.net,fp,graph,text)
  sparse=evidence(terms,self.indexed)
  return retrieval(dense,sparse,self.refs,self.sparse,self.source)
 def candidates(self,terms,fp,ordered,extra,neighbors):
  block={};mass={}
  for key in KINDS:
   for cap in (1024,16384):
    tag=key+str(cap)
    block[tag]=retrieve(terms[key],self.indexed[key],cap,self.archive.packed,fp)
   mass[key]=term_mass(terms[key],self.indexed[key]),self.profile[key]
  block['native']=dict(ids=neighbors[0],score=neighbors[1].astype('f2').astype('f'))
  z=fields.build_part(block,[ordered['ids'],extra['panel']],0,self.archive.prior,self.eligible,self.archive.chem,mass)
  return pair_table(z)
 def score(self,strings,batch,slate,graph,language,*,device,neighbours=None):
  require(len(strings)==len(batch.fp)==len(slate.ids)>0,'unaligned query')
  require(len(strings)<=BLOCK,'call in blocks of at most 160 molecules')
  if neighbours is None:neighbours=self.archive.search(batch.fp,device=device)
  terms=chemistry(strings,batch.fp,self.indexed)
  t,s=self.donors(terms,batch.fp,graph,language)
  ordered,x,edits=fields.features(self.archive,batch,slate,self.eligible,strings,neighbours)
  edits=pair_table(edits)
  rare=self.candidates(terms,batch.fp,ordered,edits,neighbours)
  ctx=compose(ordered,x,edits,rare,self.archive.priors,t,s,self.responses,self.groups,self.eligible)
  raw=predict(ctx,self.models,self.names,self.threads)
  return SimpleNamespace(ids=ctx['ids'],source=ctx['layer'],scores=raw,chosen=self.index[t],similarities=s,
   unindexed={k:np.bincount(u['row'],weights=~u['known'],minlength=len(strings)).astype('i4')for k,u in terms.items()})
 def apply(self,record,reviewed):
  return exchange(record.ids,record.source,record.scores,reviewed,self.eligible)
