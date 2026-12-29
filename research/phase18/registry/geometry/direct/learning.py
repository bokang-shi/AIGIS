"""Direct chemistry–pocket scores, without a chemical-neighbour retrieval stage."""
import torch,math
from torch import nn
from torch.nn import functional as tf
MODES=('selected','uniform','random','permuted','global','physical','shape_uniform','weighted')
def config(mode,seed,epochs,batch=768):
 assert mode in MODES
 return dict(mode=mode,seed=seed,epochs=epochs,batch=batch,lr=.0016,decay=.04,dim=64,hid=192,drop=.15,
      teacher=.10 if mode in ('selected','physical')else 0.,ridge=.35,paired=.70,assay=.65,label=.74,px=.28,alpha=0.7,balance=.32,
      active=1.00,all=.5,weak=.42)
class Tower(nn.Module):
 def __init__(self,size,h,k,drop):
  super().__init__()
  self.body=nn.Sequential(nn.Linear(size,h,bias=False),nn.LayerNorm(h),nn.SiLU(),
     nn.Dropout(drop),nn.Linear(h,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(drop*.4),nn.Linear(h,k*2,bias=False))
 def forward(self,x):
  z=self.body(x);v=z.view(*x.shape[:-1],2,-1)
  return tf.normalize(v.float(),dim=-1,eps=1.e-6)
class Conditional(nn.Module):
 def __init__(self,cfg):
  super().__init__();self.cfg=cfg;m=cfg['mode'];self.mode=m
  self.phys=m in ('physical','shape_uniform');self.globalonly=m=='global'
  h=cfg['hid'];k=cfg['dim'];p=cfg['drop']
  self.chem=Tower(32 if self.phys else 416,h,k,p)
  self.globe=Tower(1280,h,k,p)
  self.region=Tower(170 if self.phys else 1450,h,k,p)
  self.bias=nn.Parameter(torch.zeros(3));self.slopes=nn.Parameter(torch.zeros(3))
 def query(self,x):
  return self.chem((x[:,:32]if self.phys else x).float())
 def proteins(self,whole,reg,good,prior):
  G=self.globe(whole.float())if not self.phys else None
  L=self.region((reg[:,:,1280:]if self.phys else reg).float())if not self.globalonly else None
  # Four real regions or a null term. A soft floor leaves every real
  # receptor region reachable. Absent regions never enter a positive term.
  prior=.85*prior+.15*good.float()/good.sum(-1,keepdims=True).clamp_min(1)
  logp=torch.where(good,prior.clamp_min(1.e-7).log(),-1.e4)
  return G,L,logp,good.any(-1)
 def matrix(self,chem,prot):
  g,l,logp,live=prot
  q=chem.transpose(0,1)
  base=0.
  if g is not None:
   base=torch.bmm(q,g.permute(1,2,0)).float()*20.
   if l is None:return base
  proj=torch.bmm(q,l.flatten(0,1).permute(1,2,0)).float()
  proj=proj.view(2,len(chem),len(logp),4)
  # Aggregate matched region scores as a prior-weighted exponential mean.
  # Receptor-independent chemical constants cancel in the contrastive task.
  local=torch.logsumexp(proj*12.+logp[None,None],-1).masked_fill(~live[None,None],0.)*1.5
  if self.phys:return local
  return base+torch.where(live[None,None],self.cfg['alpha']*(local-base),0.)
 def paired(self,c,prot,ii):
  g,l,logp,live=prot
  base=0.
  if g is not None:
   base=(g[ii]*c).sum(-1)*20.
   if l is None:return base,None
  logits=(l[ii]*c[:,None]).sum(-1)*12.+logp[ii,:,None]
  local=(logits.logsumexp(1)*1.5).masked_fill(~live[ii,None],0.)
  if self.phys:return local,logits
  return base+torch.where(live[ii,None],self.cfg['alpha']*(local-base),0.),logits
def terms(model,prot,pack,indices,steps,draws):
 c=model.cfg;chem=pack['chemical'];row=pack['x'];d=pack['d']
 y=pack['y'][indices];t=d[indices];q=model.query(chem[row[indices]])
 exposure,response=model.matrix(q,prot).unbind(0)
 # Competing, unmeasured targets compete only in the retrieval loss.
 # Binary/censored/within-assay/within-compound signals use observed pairs.
 prior=pack['visit_prior'][None,:];penalty=pack['sample_w'][t]
 reconstruct=tf.cross_entropy(exposure+prior,t,reduction='none')
 strong=tf.cross_entropy(exposure+.85*response+prior,t,reduction='none')
 weak=tf.cross_entropy(exposure-.85*response+prior,t,reduction='none')
 retrieval=((c['all']*reconstruct+c['active']*strong*y+c['weak']*weak*(1.-y))*penalty).mean()
 ep=pack['ep'][indices];v=response.gather(1,t[:,None]).flatten()
 z=(.65+model.slopes[ep].sigmoid())*v+model.bias[ep]
 conditional=(tf.binary_cross_entropy_with_logits(z,y,reduction='none')*penalty).mean()
 px=pack['bound'][indices];direction=pack['direct'][indices]
 residual=.65*z-px
 error=torch.where(direction==0,residual,tf.relu(-direction*residual))
 potency=(tf.smooth_l1_loss(error,torch.zeros_like(error),reduction='none')*penalty).mean()
 def contrast(name):
  pairs=pack[name]
  draw=torch.randint(len(pairs),(steps,),device=chem.device,generator=draws);ids=pairs[draw].reshape(-1)
  latent=model.query(chem[row[ids]])
  score=model.paired(latent,prot,d[ids])[0][:,1].view(-1,2)
  return tf.softplus(.15-score[:,0]+score[:,1]).mean()
 matched=contrast('select');within=contrast('assay')
 teach=retrieval.new_zeros(())
 i=torch.randint(len(pack['teacher']),(12,),device=chem.device,generator=draws)
 if c['teacher']:
  pair=pack['teacher'][i];q0=model.query(chem[pair[:,0]])
  _,v0=model.paired(q0,prot,pair[:,1])
  logp=(v0[:,:,0]*.65+v0[:,:,1]*.35).log_softmax(1)
  teach=-(pack['contact'][i]*logp).sum(1).mean()
 else:
  # Keep query-dropout RNG consumption matched to the real site arm.
  # No contact truth is referenced by this control.
  with torch.no_grad():model.query(chem[:12])
 total=retrieval+c['label']*conditional+c['px']*potency+c['paired']*matched+c['assay']*within+c['teacher']*teach
 return total,torch.stack([v.detach()for v in (total,retrieval,conditional,potency,matched,within,teach)])

