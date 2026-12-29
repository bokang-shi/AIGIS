"""Frozen unlabeled distribution of structure nominations under historical inputs."""
import torch,math,os,sys,time,numpy as np
import torch.nn.functional as F
import spatial_reference18 as hist
import paths18 as path
if path.LOCAL:sys.path.append(str(path.R.parents[1]/'venv/Lib/site-packages'))
from spatial_cpu import Spatial,PACK_SHA
from projection_cpu import Projected,PROJECTION_SHA
ROOT=hist.a.CLEAN
def tensors(src,dev):
 return {k:torch.tensor(v,device=dev)for k,v in src.items()if v.dtype.kind in 'fb'}
class ContactSurface:
 def __init__(self,device='cuda'):
  self.site=Spatial(ROOT/'spatial/portable/sitepack.npz',strict_versions=False)
  self.pro=Projected(self.site,ROOT/'latent/projection.npz','cover_standard')
  self.device=device
  self.a=tensors(self.site.a,device);self.p=tensors(self.pro.p,device)
  self.prior=torch.as_tensor(self.site.prior,device=device).float()
  self.known=torch.tensor(self.site.support,device=device)
 def encode(self,fp,phys):
  a=self.a
  n=lambda x:F.normalize(x,dim=-1,eps=1.e-12)
  chem=n(torch.asinh(torch.as_tensor(phys,device=self.device).float()/a['scale']))@a['phys_proj']*.5
  bits=torch.as_tensor(np.unpackbits(fp,axis=2),device=self.device).float()
  for j,m in enumerate(a['fp_proj']):chem.add_((n(bits[:,j])@m)*math.sqrt(.75/5))
  return chem
 def predict(self,x):
  a=self.a;p=self.p
  def pred(bank,key,typ):
   u=lambda k:bank[key+'_'+k]
   z=torch.clamp((x-u('loc'))/u('sd'),-5.,5.)@u('A').T
   z=F.layer_norm(z,(z.shape[1],),u('gain'),u('bias'),eps=1.e-5)
   v=F.normalize(F.silu(z)@u('B').T,dim=1,eps=1.e-12)
   return (v@u(typ).T)*16.
  local=[];global0=[];spatial=[]
  for i in range(3):
   lead=pred(a,'site'+str(i),'keys').view(len(x),20429,4)+a['prior']
   backup=pred(a,'fallback'+str(i),'keys')
   spatial.append(torch.where(a['has_af'][None],torch.logsumexp(lead,dim=2),backup))
   base='latent'+str(i)
   local.append(torch.logsumexp(pred(p,base,'vectors').view(len(x),20429,4)+p[base+'_prior'],dim=2))
   global0.append(pred(p,'global'+str(i),'vectors'))
  l=torch.stack(local).mean(0);g=torch.stack(global0).mean(0)
  z=((l-p['latent_mu'])/p['latent_sd']+(g-p['global_mu'])/p['global_sd'])*.5
  return dict(site=torch.stack(spatial).mean(0)+self.prior,
     cover_standard=z+p['coverage'],standard=z+p['sequence'],
     sequence_joint=((l-p['latent_ln'])+(g-p['global_ln']))*.5+p['sequence'])
def percentiles(x,n):
 return torch.quantile(x,torch.as_tensor([.50,.95,.995],device=x.device),dim=0)
@torch.inference_mode()
def run():
 tag='structure_nomination_history'
 if (path.J/(tag+'.json')).exists():path.verified(tag);return
 tic=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 torch.cuda.set_per_process_memory_fraction(.51)
 src=ROOT/'joint/assignments.npz'
 assert path.sha(src)==hist.ASSIGN and path.sha(hist.a.R17/'prints.npy')==hist.FPRINT
 z=path.read(src,'dates','axis_sha256','molecules','physical')
 assert str(z['dates'])==hist.GUARD and str(z['axis_sha256'])==hist.a.SHA
 sel=np.random.default_rng(hist.SEED).choice(len(z['molecules']),hist.COUNT,replace=False)
 rows=z['molecules'][sel]
 fp=np.load(hist.a.R17/'prints.npy',mmap_mode='r')[rows]
 phys=z['physical'][sel];m=ContactSurface()
 ok=m.predict(m.encode(fp[:16],phys[:16]))
 for k,v in [('site',m.site),('cover_standard',m.pro)]:
  old=v.score(fp[:16],phys[:16]);new=ok[k].cpu().numpy()
  delta=abs(old-new).max();drift=np.mean(np.argsort(-old,axis=1)[:,:12]!=np.argsort(-new,axis=1)[:,:12])
  path.stamp('control',k,delta,drift);assert delta<.00005 and drift<.01
 slots={};total={};sq={};vals={}
 for i in range(0,len(fp),160):
  s=slice(i,i+160)
  for k,x in m.predict(m.encode(fp[s],phys[s])).items():
   if k not in total:total[k]=sq[k]=0.
   total[k]=total[k]+x.sum(0,dtype=torch.float64);sq[k]=sq[k]+(x*x).sum(0,dtype=torch.float64)
   for name,v in [(k+'_all',x),(k,x.masked_fill(m.known[None],-1.e4))]:
    a,b=v.topk(32,dim=1)
    slots.setdefault(name,[]).append(b.short().cpu().numpy())
    vals.setdefault(name,[]).append(a.half().cpu().numpy())
  if i%3200==0:path.stamp('nominations',i,round(time.time()-tic,2))
 dest=path.O/'spatial/historical.npz';arr={}
 for k in total:
  u=total[k]/len(fp);sd=(sq[k]/len(fp)-u**2).clamp_min(0).sqrt()
  arr[k+'_mean']=u.float().cpu().numpy();arr[k+'_sd']=sd.float().cpu().numpy()
 for key,plist in slots.items():
  ids=np.concatenate(plist);arr[key]=ids;arr[key+'_values']=np.concatenate(vals[key])
  arr[key+'_counts']=np.stack([np.bincount(x,minlength=20429)for x in ids.T]).astype('i4')
  if not key.endswith('_all'):assert not m.site.support[ids].any()
 path.save(dest,**arr,origin=rows,known=m.site.support,observed=m.site.observed,axis_sha256=hist.a.SHA)
 path.done(tag,[dest],code=path.sha(path.Path(__file__)),seed=hist.SEED,population=len(fp),
   sources=[hist.ASSIGN,hist.FPRINT,hist.GUARD,PACK_SHA,PROJECTION_SHA],seconds=time.time()-tic)
if __name__=='__main__':run()
