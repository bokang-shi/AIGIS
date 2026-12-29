"""Build reference-only signed assay sets for an individual cold pair."""
from split18 import *
from types import SimpleNamespace
import torch
from torch.nn import functional as TF
def dev(x,dtype=torch.float32):return torch.as_tensor(x,dtype=dtype,device='cuda')
def long(x):return dev(x,torch.long)
def sim(x):return TF.normalize(x)@TF.normalize(x).T
def bundle(z,name):
 # Unary feature maps and static pairwise distances only. Do not fit an
 # embedding or standardise using any held entities.
 h=[]
 for j in range(5):
  y=dev(np.unpackbits(z['bits'][:,j],axis=1));w=y.sum(1);prod=y@y.T
  h.append((prod/(w[:,None]+w[None,:]-prod).clamp_min(1.)).half())
 del y,prod
 for j in range(3):
  h.append(sim(dev(z['graph'][:,j])).half())
 raw=dev(np.nan_to_num(z['properties'],nan=0.,posinf=0.,neginf=0.))
 h.append(sim(raw.sign()*raw.abs().log1p()).half())
 ds=torch.stack(h,2);del h
 seq=read(HOME/(name+'.npz'),'tr','quad')
 ts=torch.stack([dev(seq['tr']),dev(seq['quad']),sim(dev(z['ph'])),
    *[sim(dev(z['esm'][:,j]))for j in range(2)]],2)
 ts[:,:,-2:]=(ts[:,:,-2:]-1.)*25
 assert ds.isfinite().all() and ts.isfinite().all()
 return SimpleNamespace(drug=long(z['drug']),protein=long(z['t']),D=ds,T=ts,y=dev(z['y']))
def pool(g,x,n):
 return x.new_zeros((*x.shape[:-1],n)).scatter_add_(-1,g.expand_as(x),x)
def history(b,r,seed):
 r=long(np.random.default_rng(seed).permutation(r))
 d,i=torch.unique(b.drug[r],return_inverse=True)
 t,j=torch.unique(b.protein[r],return_inverse=True)
 y=b.y[r]*2.-1.
 def node(g,n):
  c=pool(g,torch.ones_like(y),n)
  s=pool(g,y,n)
  m=s/(2.+c)
  return c[g],m[g],(s[g]-y)/(c[g]+1.)
 a,f,h=node(i,len(d));s,u,v=node(j,len(t))
 # Empirical-Bayes leave-edge baselines have priors fixed at neutrality.
 signs=torch.stack((y,f,u,h,v,y-f,y-u,y-.5*(f+u)),1)
 support=torch.stack((a.log()*.6,s.log()*.4),1)
 return SimpleNamespace(d=d,i=i,t=t,j=j,y=y,signs=signs,support=support)
def std(x,eps):
 m=x.mean(1,keepdim=True);s=x.std(1,correction=0,keepdim=True)
 return ((x-m)/s.clamp_min(eps)).clamp(-6.,9.)
def weighted_history(similarity,y,t,n):
 # Among observations at a single donor, compare this edge to
 # competing candidates by affinity to the query's opposite endpoint.
 w=(similarity*.83).clamp(-6.,5.).exp()
 s=pool(t,w,n);m=pool(t,w*y[None],n)/(s+1.8)
 return m[:,t],w/(s[:,t]+.5)
def grab(x,index):
 return torch.gather(x,1,index)
def query_pairs(b,h,q,choice='both'):
 d=b.D[b.drug[q][:,None],h.d[None]].float()
 t=b.T[b.protein[q][:,None],h.t[None]].float()
 ds=std(d,.004);ts=std(t,.004)
 # Each side's individual scores and proximity in conjunction.
 a=(ds[:,:,:5].mean(2)*.72+ds[:,:,5:].mean(2)*.28)[:,h.i]
 c=(ts[:,:,:2].mean(2)*.41+ts[:,:,2:].mean(2)*.59)[:,h.j]
 strength=1./(1.+h.support.sum(1)[None])
 both=a+c+.64*torch.minimum(a,c)
 # Include control donors drawn by a fixed label-free permutation.
 view=torch.cat([torch.topk(v,24,dim=1).indices for v in
   (a+.11*c,c+.11*a,both,both+.98*strength)],1)
 random=torch.arange(32,device='cuda')[None].expand(len(q),-1)
 idx=torch.cat([view,random],1)
 g=torch.arange(len(idx),device='cuda')[:,None]
 dx=h.i[idx];tx=h.j[idx]
 w0,p0=weighted_history(a,h.y,h.j,len(h.t));w1,p1=weighted_history(c,h.y,h.i,len(h.d))
 def feed(x):return torch.stack([grab(y,idx)for y in x],2)
 label=torch.cat([h.signs[idx],feed((w0,w1))],2)
 feature=torch.cat([ds[g,dx],ts[g,tx],feed((a,c,both*.4,p0,p1)),h.support[idx],
  d[g,dx,:5]*3,t[g,tx,:2]*3],2)
 return torch.cat([feature,label],2)
def offer(b,z,r,q,seed):
 exclude(z,r,q)
 h=history(b,r,seed);out=[]
 for a in long(q).split(256):out.append(query_pairs(b,h,a).half())
 return torch.cat(out,0)
def episodes(b,z,r,q,seed,design):
 # Each held intersection uses only the complementary training groups.
 inner=[]
 for j in range(design):
  ids=seed+12947*j
  rng=np.random.default_rng(ids)
  def group(key):
   u,k=np.unique(z[key][r],return_inverse=True)
   return (rng.permutation(len(u))%3)[k.ravel()]
  d=group('dc');t=group('tc');x=None
  for k in range(9):
   a=r[(d!=k//3)&(t!=k%3)];h=(d==k//3)&(t==k%3)
   f=offer(b,z,a,r[h],ids+k)
   if x is None:x=f.new_empty((len(r),*f.shape[1:]))
   x[long(np.where(h)[0])]=f
  assert torch.isfinite(x).all()
  inner.append(x)
 held=offer(b,z,r,q,seed+19199)
 # Recompute several queries from their molecular and receptor identities,
 # in a different order, with no other query labels available.
 short=np.array([3,5,2,3,0])
 np.testing.assert_allclose(held[long(short)].cpu().numpy().astype('f'),
    offer(b,z,r,q[short],seed+19199).cpu().numpy().astype('f'),rtol=.003,atol=.004)
 return inner,held
