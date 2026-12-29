"""Full-axis evidence construction for nested, support-aware competition.
The same function scores pseudo-cold and true queries. No support group or outcomes
from the test set are passed as features. Unknown protein annotations have explicit flags.
"""
from episodes18 import *
import torch.nn.functional as nnf
HARD=112
WIDTH=176
TAGS=('seq','domain','structure','function','network','early','seqdom','multiview','pre24')
def side_inputs():
 axis18=axis();z=read(A/'full/embeddings.npz','names','quality','acc')
 assert np.array_equal(z['acc'],axis18['acc'])
 a={'length':np.log1p(axis18['length']).astype('f')};v=z['quality']
 for k in ('pfam','interpro','ontology_mf','ontology_bp','ontology_cc','reactome','complex','biogrid','string_experimental','string_coexpression','before24_mf'):
  score=v[:,z['names'].tolist().index(k),1]
  a[k+'_present']=(score>0).astype('f')
  if k in ('pfam','interpro','ontology_mf','reactome','string_experimental'):a[k+'_density']=np.log1p(score.clip(0))
 x=read(I/'structure/shape.npz','mask','quality','acc')
 assert np.array_equal(x['acc'],axis18['acc'])
 a['struct_present']=x['mask'].astype('f')
 a['struct_quality']=np.where(x['mask'],np.nan_to_num(x['quality']),0.).astype('f')
 return a
def stretch(x):return torch.sign(x)*torch.log1p(3200.*x.abs())
def unit(w):return w/w.amax(1,keepdim=True).clamp_min(.003)
def reduce_weights(sim,tag):
 # No self or exact-sequence edges remain. A missing edge has zero strength.
 positive=sim.clamp(0,1)
 raw=torch.expm1(positive*4.6)
 yield 'sum',unit(raw)
 if tag in ('seq','seqdom','multiview','pre24'):
  local=(hubnorm(sim)-1.35).clamp(0,8).pow(2.35)*(positive>0).float()
  yield 'local',unit(local)
  b=positive.topk(8,dim=0).values.mean(0)
  c=positive.topk(15,dim=1).values.mean(1)
  w=2*positive-.76*b[None,:]-.76*c[:,None]
  norm=torch.expm1((w.clamp(0,1.7)*5.))
  yield 'reciprocal',unit(norm)
class FeatureBank:
 def __init__(self,f,j,s,device='cuda'):
  assert set(f)==set(SOURCE)|{'n'} and f['n']==len(axis()['acc'])
  self.device=device;self.dtype=torch.float16 if device=='cuda'else torch.float32
  self.n=f['n'];self.q=len(j)
  self.d,self.r,self.counts,self.aux=responses(f,j,s)
  assert len(self.d)>=20
  self.d_t=tensor(self.d.astype(np.int64),device)
  static=side_inputs()
  self.static={'a_'+k:tensor(x,device)for k,x in static.items()}
  self.static['x_known']=self.expand(torch.ones(len(self.d),device=device))
  for k,x in self.counts.items():self.static['x_'+k]=self.expand(tensor(np.log1p(x).astype('f'),device))
  self.kernels={};self.sims={}
  groups=tensor(axis()['seq_group'],device)
  equivalent=groups[self.d_t,None]==groups[None,:]
  for tag,raw in spaces(f,device):
   if tag not in TAGS:continue
   # spaces() uses seq downstream. Never mutate its yielded tensor.
   sim=raw.masked_fill(equivalent,0.)
   assert torch.isfinite(sim).all()
   profile=sim.clamp_min(0).topk(6,dim=0).values
   self.static['b_'+tag+'_peak']=profile[0]
   self.static['b_'+tag+'_spread']=profile[0]-profile[-1]
   if tag in ('seq','domain','function','multiview'):
    self.static['b_'+tag+'_size']=torch.log1p((sim>.35).float().sum(0))
   if tag in ('seq','domain','structure','function','multiview','pre24'):
    self.sims[tag]=sim.to(self.dtype)
   for kind,m in reduce_weights(sim,tag):
    assert torch.count_nonzero(m[equivalent])==0 and torch.isfinite(m).all()
    self.kernels[(tag,kind)]=m.to(self.dtype)
  assert {k[0]for k in self.kernels}==set(TAGS)
  assert all(z.shape==(self.n,)and torch.isfinite(z).all()for z in self.static.values())
  # Fixed random key only for ranking exact ties, without protein identity preference.
  self.tie=tensor(np.random.default_rng(502419).random(self.n,dtype='f'),device)
 def expand(self,a):
  z=torch.zeros((*a.shape[:-1],self.n),device=self.device,dtype=a.dtype)
  z[...,self.d_t]=a
  return z
 def batch(self,s,e):
  assert 0<=s<e<=self.q
  b=e-s;d=self.device;fields={}
  def add(k,x):
   assert k not in fields and x.shape in ((b,self.n),(self.n,),(b,1))
   fields[k]=x.expand(b,self.n).to(self.dtype)
  for key,z in self.static.items():add(key,z)
  a={k:tensor(v[s:e],d)for k,v in self.r.items()}
  for k,v in self.aux.items():add('q_'+k,tensor(v[s:e,None],d))
  for key,z in a.items():add('x_'+key,self.expand(stretch(z)))
  # Conditional on the top ligand-backed donors and their complete response distribution.
  direct=.57*a['pos0']+.43*a['pos1']
  negative=.57*a['neg0']+.43*a['neg1']
  dose=.55*a['dose0']+.45*a['dose1']
  lead,who=direct.topk(3,dim=-1);wneg,weak=negative.max(-1)
  for tag,sim in self.sims.items():
   prefix='p_'+tag+'_'
   first=sim[who[:,0]]*(lead[:,:1]>0)
   other=sim[who[:,1]]*(lead[:,1:2]>0)
   last=sim[who[:,2]]*(lead[:,2:3]>0)
   add(prefix+'first',first)
   add(prefix+'secondary',torch.maximum(other,last))
   add(prefix+'weak',sim[weak]*(wneg[:,None]>0))
  # Matrix products for every one of 20,429 recipients, independent of measured status.
  votes=dict(active=direct,weak=negative,dose=dose,sharp=a['pos1'],broad=a['pos0'])
  rank_src=[]
  for (tag,kind),weights in self.kernels.items():
   multi=tag in ('seq','domain','multiview','seqdom','pre24')
   terms=('active','weak','dose','sharp','broad')if multi and kind=='sum'else ('active','weak')
   z=(torch.cat([votes[k]for k in terms],dim=0).to(self.dtype)@weights).float().split(b,dim=0)
   for name,channel in zip(terms,z):
    field='p_'+tag+'_'+kind+'_'+name
    add(field,stretch(channel))
   if (tag,kind)in [('seq','local'),('multiview','sum'),('multiview','reciprocal'),('seqdom','sum'),('pre24','local'),('domain','sum'),('structure','sum'),('function','sum')]:
    rank_src.append(z[0]-.26*z[1])
  raw=self.expand(direct-.26*negative)
  rank_src.extend([raw,self.expand(a['pos1']-.15*a['neg1'])])
  # Nomination ignores all hidden and test labels. Ranks are contextual features.
  ballot=torch.zeros_like(raw)
  for i,r in enumerate(rank_src):
   norm=r/r.abs().amax(1,keepdim=True).clamp_min(1.e-5)
   v,j=(norm+self.tie*1.5e-7).topk(256,dim=-1)
   weight=(1.6 if i in (0,1,2,8,9)else 1.)/(2.+torch.arange(256,device=d,dtype=torch.float32)**.75)
   ballot.scatter_add_(1,j,weight[None,:]*(v>1.e-6))
  # Keep ballot strictly separate from predictive features, so an ablation has no
  # indirect access to removed channels through the order of the slates.
  return torch.stack(list(fields.values()),dim=-1),tuple(fields),ballot+self.tie*1.e-7,raw
def exposure(features,slate,sup,start,rng,donors):
 """Record the natural shortlist before adding training-only observations to the loss.
 Never call in outer inference. Training-only positive injection is separately flagged.
 """
 e=start+len(features);n,width=features.shape[:2];device=features.device
 assert width==len(axis()['acc'])and not np.issubdtype(slate.dtype,np.floating)
 onehot=np.zeros((n,width),'i1')
 a,b=np.searchsorted(sup['q'],[start,e]);q=sup['q'][a:b]-start;t=sup['t'][a:b]
 onehot[q,t]=np.where(sup['y'][a:b]==1,1,-1)
 cold=np.zeros_like(onehot,bool);cold[q,t]=sup['hidden'][a:b]
 present=np.zeros_like(cold)
 row=np.arange(n)[:,None]
 present[row,slate]=1
 active=onehot>0
 extra=(onehot!=0)&~present
 # Include missing observed interactions for supervision; no credit in natural retrieval.
 counts=extra.sum(1);room=WIDTH-HARD
 metric={'extra_pairs':int(counts.sum()),'truncated_pairs':int((counts-room).clip(0).sum()),
  'active':int(active.sum()),'active_cold':int((active&cold).sum()),'active_natural':int((active&present).sum()),
  'cold_natural':int((active&present&cold).sum())}
 out=np.empty((n,WIDTH),np.int32);out[:,:HARD]=slate
 inclusion=np.ones((n,WIDTH),'f');isdonor=np.zeros(width,bool);isdonor[donors]=True
 # Keep donor-supported and genuinely unrestricted random background in the loss.
 for i in range(n):
  captured=rng.permutation(np.flatnonzero(extra[i]))[:room]
  present[i,captured]=1
  left=room-len(captured);nd=min(left//3,len(donors))
  take=donors[~present[i,donors]]
  v=rng.choice(take,min(nd,len(take)),replace=False)
  present[i,v]=1
  remaining=left-len(v)
  # Rejection sampling draws from the full universe without querying outcomes.
  w=rng.integers(width,size=remaining+28)
  _,first=np.unique(w,return_index=True);w=w[np.sort(first)];w=w[~present[i,w]]
  if len(w)<remaining:w=rng.choice(np.flatnonzero(~present[i]),remaining,replace=False)
  out[i,HARD:]=np.r_[captured,v,w[:remaining]]
  # Marginal probability of drawing each sampled background pair. Never a feature.
  chance=len(v)/max(1,len(take))
  pfull=remaining/max(1,width-int(present[i].sum()))
  j=HARD+len(captured);bg=out[i,j:]
  inclusion[i,j:]=np.where(isdonor[bg],chance+(1-chance)*pfull,pfull)
 assert (np.diff(np.sort(out,axis=1),axis=1)>0).all()
 z=features[torch.arange(n,device=device)[:,None],tensor(out.astype('i8'),device)].to(torch.float16).cpu().numpy()
 assert np.isfinite(z).all()
 assert ((inclusion>0)&(inclusion<=1)).all()
 return z,out,onehot[row,out],cold[row,out],inclusion,metric
def training_features(f,sup,seed,device):
 j,s=inner_nn(*fingerprints(f,sup['ix']),device)
 n=len(j);block=96 if device=='cuda'else 4
 bank=FeatureBank(f,j,s,device);rng=np.random.default_rng(seed)
 metrics={};parts=[];alphabet=None
 for a in range(0,n,block):
  b=min(n,a+block);x,names,v,raw=bank.batch(a,b)
  if alphabet is None:alphabet=names
  assert alphabet==names
  slate=v.topk(HARD,dim=1).indices.cpu().numpy()
  *sample,audit=exposure(x,slate,sup,a,rng,bank.d)
  parts.append(sample)
  for key,value in audit.items():metrics[key]=metrics.get(key,0)+value
  del x,v,raw
 data=dict(zip(('features','ids','labels','cold','inclusion'),[np.concatenate(seq)for seq in zip(*parts)]))
 assert data['features'].shape==(n,WIDTH,len(alphabet))
 assert data['labels'].shape==(n,WIDTH)
 assert int(metrics['active'])==sup['y'].sum()
 return dict(names=np.asarray(alphabet),**data),metrics
def prepare(name,p,device,tiny=False,count=4096):
 """Checkpoint each independent inner fit and validate the exact training inputs."""
 scripts=code_id([HERE/n for n in ['episodes18.py','slate18.py']]+[HERE.parent/'engine'/n for n in ['route18.py','panel18.py','paths18.py']])
 assets={str(x.relative_to(I)):sha(x)for x in [I/'structure/shape.npz']+[A/'full'/k for k in ['axis.npz','esm.npy','embeddings.npz','interpro.npz','pfam.npz']]}
 reference=bank_id(p);jobs=[];ban=np.zeros(len(p['lig']),bool)
 for k,kind in enumerate(('sequence','domain')):
  fold=assignments(p,kind)
  for h in (range(1)if tiny else range(GROUPS)):
   idx=k*GROUPS+h;seed=718934+idx
   f,sup,audit=episode(p,fold,ban,idx,count,tiny)
   key=f'{name}_{kind}_{h}'+('_smoke'if tiny else '')
   path=CACHE/name/(key+'.npz');record=REPORT/name/(key+'.json')
   tags=dict(code=scripts,assets=assets,training=reference,seed=seed,episode=audit,device=device)
   jobs.append((path,record));start=time.time()
   if check(path,tags,record):
    stamp('reused',key);continue
   stamp('episode',key,audit['rows'],audit['queries'],audit['omitted_docs'])
   data,stats=training_features(f,sup,seed,device)
   save(path,**data,query=sup['ix'])
   receipt(path,tags,record,seconds=round(time.time()-start,2),stats=stats,numeric_features=len(data['names']))
   stamp('saved',key,len(data['names']),round(time.time()-start,1),'s',stats)
   del data;gc.collect()
 return jobs

