"""Dense search over the approved human molecular context graph.

No outcome labels are used to select or pad candidates. The query-relative
background is computed against the frozen references only. Edge normalisers
are fitted using the gallery, not the batch or any test set. Stage one of
the evidence-conditioned retrieval experiment.
"""
from ligand_context18 import *
import math,sys
K=40
FIELDS=('circular','feature','path','pairs','torsions','hybrid','graph','text','reference_z','query_z',
        'ref_mu','ref_sigma','ref_peak','r2_ratio','size_ratio','frequency','partners','typed_partners','count',
        'contact','ligand','reaction','cofactor','max_hybrid','max_dense','max_adj','density','mean_adj',
        'maximum_others','max_contrast','topgap','max_context','selected','relative')
def normalize(x):
 return torch.nn.functional.normalize(x,dim=-1,eps=1.e-6)
def unpack(x):
 sh=torch.arange(8,device=x.device,dtype=torch.uint8)
 u=((x[...,None]>>sh)&1).view(len(x),5,2048).transpose(0,1).contiguous().half()
 return u,u.sum(-1,dtype=torch.float32)
class Index:
 def __init__(self,g,device):
  self.dev=device;self.g=g
  self.ref,self.mass=unpack(self.tensor(g['fp']))
  z=self.tensor(g['molecule']).float();self.mu=z.mean(0);self.std=z.std(0).clamp_min(.07)
  self.gm,self.tx=self.project(z)
  self.group=self.tensor(g['group']).long();self.ent=self.tensor(g['entity']).long()
  self.width=len(g['recipient']);self.nref=len(g['fp'])
  self.kind=self.tensor(g['kind']).long()
  self.partners=self.tensor(np.bincount(g['group'])).float()
  self.degree=self.tensor(np.bincount(g['entity'])).float()
  self.typed=self.tensor(np.bincount(g['group']*4+g['kind'],minlength=self.width*4)).float()
  self.edge_type=self.group*4+self.kind
  self.ids=torch.arange(len(self.group),device=device)
  self.evidence=self.tensor(g['support']).float()
  self.penalty=(1./(1.+.13*self.typed[self.edge_type].log1p()))*(1./(1.+.17*self.degree[self.ent].log()))
  self.dense_bias=torch.where(self.kind==0,1.,.84)
  self.background()
 def tensor(self,x):return torch.as_tensor(x,device=self.dev)
 def project(self,z):
  z=((z-self.mu)/self.std).clip(-6,6)
  return normalize(z[:,:256]).half(),normalize(z[:,256:]).half()
 def compare(self,x,m,keys):
  v=[];match=None;identical=None
  for j in range(5):
   overlap=(x[j]@self.ref[j].T).float()
   intersection=overlap/(m[j,:,None]+self.mass[j,None,:]-overlap).clamp_min(1)
   same=(overlap==m[j,:,None])&(overlap==self.mass[j,None,:])&(overlap>0)
   if j==0:match=same
   identical=same if identical is None else identical|same
   v.append(intersection)
  a,b,f,h=keys
  for u in (a,b):
   for k in (f,h):match=match|(u[:,None]==k[None,:])
  score=.36*v[0]+.16*(v[1]+v[2]+v[3]+v[4])
  return v,score.masked_fill(match,0.),match,identical
 def background(self):
  k=self.g;keys=chemical_keys(dict(conn=k['raw'],neutral=k['neutral']),k)
  a,b,f,h=[self.tensor(w)for w in keys];moments=[]
  for i in range(0,self.nref,256):
   sl=slice(i,i+256)
   vals,mix,exclude,aliases=self.compare(self.ref[:,sl],self.mass[:,sl],(a[sl],b[sl],f,h))
   n=(~exclude).sum(1)
   mean=mix.sum(1)/n
   sigma=((mix**2).sum(1)/n-mean**2).clamp_min(.000676).sqrt()
   top=mix.topk(16,1).values.mean(1)
   moments.append(torch.stack((mean,sigma,top)))
  self.rmu,self.rsd,self.nearest=torch.cat(moments,1)
 def combine(self,edge,reduce='amax'):
  result=edge.new_full((len(edge),self.width),-2048. if reduce=='amax'else 0.)
  return result.scatter_reduce_(1,self.group[None,:].expand_as(edge),edge,reduce=reduce,include_self=True)
 def shortlist(self,u,z,tokens):
  x,m=unpack(u);a,b,f,h=tokens
  views,mix,skip,strict=self.compare(x,m,(a,b,f,h))
  graph,language=self.project(z)
  graph=(graph@self.gm.T).float();language=(language@self.tx.T).float()
  emb=.62*graph+.38*language
  count=(~skip).sum(1).clamp(min=1)[:,None]
  avg=mix.sum(1,keepdim=True)/count
  sigma=(mix.square().sum(1,keepdim=True)/count-avg.square()).clamp_min(.000676).sqrt()
  rz=((mix-self.rmu)/self.rsd).clamp(-5,12)
  qz=((mix-avg)/sigma).clamp(-5,12)
  adjusted=(.42*(rz.clamp_min(0)+qz.clamp_min(0))+4.2*(mix-.5*self.nearest).clamp_min(0))
  dense=(emb-.12).clamp_min(0.)
  edge=adjusted.index_select(1,self.ent)*self.penalty
  adj=edge.masked_fill(skip.index_select(1,self.ent),-32.)
  c=mix.index_select(1,self.ent)
  e=dense.index_select(1,self.ent)*self.penalty
  # Competing chemistry, two molecular encoders, and rarity in the same search.
  rank=(edge+1.12*c+1.45*e+.6*views[0].index_select(1,self.ent))*self.dense_bias
  rank=rank.masked_fill(adj<0.,-32.)
  best=self.combine(rank)
  # Select a witness with the smallest stable edge index on within-protein ties.
  witness=torch.where(rank==best.index_select(1,self.group),self.ids[None,:],len(self.ids))
  picked=witness.new_full(best.shape,len(self.ids))
  picked.scatter_reduce_(1,self.group[None,:].expand_as(witness),witness,reduce='amin',include_self=True)
  # Stable outer tie rule, independent of batch composition.
  choice=torch.argsort(best,dim=1,descending=True,stable=True)[:,:K]
  at=lambda z:z.gather(1,choice)
  scores=at(best);assert scores.min()>0
  jj=at(picked);ii=self.ent[jj]
  take=lambda z:z.gather(1,ii)
  mass=self.mass[0,ii];ratio=(mass+1.)/(m[0,:,None]+1.)
  size=(self.mass.mean(0)[ii]+1.)/(m.mean(0)[:,None]+1.)
  d=self.degree[ii];freq=self.partners[choice]
  k=self.kind[jj];typed=self.typed[self.edge_type[jj]]
  maxadj=at(self.combine(adj))
  maxhybrid=at(self.combine(c))
  maxemb=at(self.combine(e.masked_fill(adj<0.,-32.)))
  mass_adj=at(self.combine(adj.clamp_min(0),'sum'))/freq
  density=at(self.combine(torch.exp((rank-best.index_select(1,self.group)).clamp(-20.,0.)*2.),'sum'))/freq
  others=scores[:,0:1].expand_as(scores).clone();others[:,0]=scores[:,1]
  z=[take(s)for s in views]+[take(s)for s in (mix,graph,language,rz,qz)]
  z+= [self.rmu[ii],self.rsd[ii],self.nearest[ii],ratio.log(),size.log(),d.log(),freq.log(),typed.log(),self.evidence[jj].log1p()]
  z+= [(k==j).float()for j in range(4)]
  z+= [maxhybrid,maxemb,maxadj,density,mass_adj,others,scores-others,scores[:,0:1]-scores,
       scores,take(adjusted),scores/scores[:,0:1]]
  assert len(z)==len(FIELDS)
  feat=torch.stack(z,2).half();assert torch.isfinite(feat).all()
  return dict(index=choice.short(),edge=jj.short(),x=feat,aliases=skip.sum(1).int(),anyfull=(strict|skip).sum(1).int())
 @torch.inference_mode()
 def query(self,q,block=192):
  a,b,f,h=[self.tensor(k)for k in chemical_keys(q,self.g)]
  for s in range(0,len(a),block):
   sl=slice(s,s+block)
   result=self.shortlist(self.tensor(q['five'][sl]),self.tensor(q['molecule'][sl]).float(),(a[sl],b[sl],f,h))
   yield {k:v.cpu().numpy()for k,v in result.items()}


PATH=O/'context'
def checkpoint(index,name,pilot=False):
 q=molecules(name)
 root=PATH/name
 n=len(q['five']);code=sha(Path(__file__))
 tic=time.time();files=[]
 # Confirm rank and feature invariance under batch-size and order changes.
 test=np.array([13,0,51,n-1,33,13,51])
 checks=[]
 for b in [1,7]:
  fixture={k:x[test]for k,x in q.items()}
  batches=list(index.query(fixture,block=b))
  checks.append({k:np.concatenate([v[k]for v in batches])for k in batches[0]})
 for k in checks[0]:
  if k=='x':np.testing.assert_allclose(checks[0][k],checks[1][k],rtol=.002,atol=5.e-4)
  else:np.testing.assert_array_equal(checks[0][k],checks[1][k])
 stamp('probe',name,checks[0]['index'][0,:4],checks[0]['x'][0,0,-3:],torch.cuda.max_memory_allocated()/2**30)
 tag='context_cache_'+name
 if pilot:return
 if (J/(tag+'.json')).is_file():verified(tag);return
 kept=alias=anyfull=0
 for i in range(0,n,8192):
  f=root/f'{i:06d}.npz'
  end=min(i+8192,n)
  if f.exists():
   data=read(f);assert str(data['code'])==code and str(data['gallery'])==GALLERY
  else:
   parts=list(index.query({k:x[i:end]for k,x in q.items()}))
   data={k:np.concatenate([v[k]for v in parts])for k in parts[0]}
   save(f,**data,source=name,code=code,gallery=GALLERY,start=i,columns=np.array(FIELDS))
  assert len(data['edge'])==end-i and np.array_equal(index.g['group'][data['edge']],data['index'])
  assert (np.diff(np.sort(data['index'],axis=1),axis=1)>0).all() and np.isfinite(data['x']).all()
  kept+=len(data['index']);alias+=int((data['aliases']>0).sum());anyfull+=int((data['anyfull']>0).sum())
  files.append(f)
  if (i//8192)%5==0:stamp(name,end,'seconds',round(time.time()-tic,1))
 assert kept==n
 done(tag,files,features=FIELDS,source=SOURCE,code=code,query=PANELS_LATE.get(name),count=n,
   seconds=time.time()-tic,alias=alias,anyfull=anyfull,depth=K,device=torch.cuda.get_device_name())
if __name__=='__main__':
 assert SCOPE=='publication'
 torch.set_num_threads(TH)
 torch.cuda.set_per_process_memory_fraction(.36)
 with torch.inference_mode():
  index=Index(gallery(),'cuda')
  for n in ['offaxis','supported_late','history']:checkpoint(index,n,'--probe'in sys.argv)

