"""Separable sign and exposure energies from reference-landmark features."""
from bridge_context18 import bundle,dev,long
from split18 import *
from torch import nn
from torch.nn import functional as tf
import torch,argparse
LAND=128;SCHEDULE=(4,10,20)
METHODS=['observed','common','noise','conditional','matched']
def axis(x,idx,seed):
 ids=torch.unique(idx)
 # Choice of landmark and standardisation use unique training IDs.
 pick=np.random.default_rng(seed).choice(len(ids),LAND,replace=False)
 basis=ids[long(pick)];view=x[:,basis].float()
 mean=view[ids].mean(0,keepdim=True);std=view[ids].std(0,keepdim=True)
 # Stabilise low-information landmarks with a per-view training scale.
 floor=.18*std.mean(1,keepdim=True)+1.e-6
 z=((view-mean)/torch.maximum(floor,std)).clamp(-4.,4.)
 return z.transpose(1,2).contiguous(),basis
class Tower(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.transform=nn.Sequential(nn.Dropout1d(.18),nn.Dropout(.22),nn.Linear(LAND,28,bias=False),nn.LayerNorm(28),
    nn.GELU(),nn.Flatten(),nn.Dropout(.33),nn.Linear(n*28,96,bias=True),nn.LayerNorm(96),nn.GELU(),
    nn.Dropout(.24),nn.Linear(96,98))
 def forward(self,x):
  z=self.transform(x);b=z[:,:2];u=z[:,2:].reshape(-1,2,48)
  return b,tf.normalize(u,dim=2)
class Conditional(nn.Module):
 def __init__(self):
  super().__init__()
  self.a=Tower(9);self.b=Tower(5)
 def forward(self,a,b,full=True):
  p,x=self.a(a);q,y=self.b(b)
  if full:
   return (p[:,None,:]+q[None,:,:]+5.5*torch.einsum('nkh,mkh->nmk',x,y))
  return p+q+5.5*(x*y).sum(2)
def objective(mode,u,y):
 n=len(u);diag=u.diagonal(dim1=0,dim2=1).T
 loss=tf.binary_cross_entropy_with_logits(diag[:,1],y)
 if mode=='observed':return loss
 s=u[:,:,1]
 if mode in ('common','noise'):
  joint=u[:,:,0]
  if mode=='noise':
   # log mass over both outcomes, compared with the product of marginals
   joint=joint+tf.softplus(s)-.5*s-math.log(2.)
  penalty=tf.softplus(-joint.diagonal()).mean()+tf.softplus(joint).mean()-math.log(4.)
  return loss+.80*penalty
 if mode=='conditional':
  pa=u[:,:,0]+tf.softplus(s)-.5*s
  norm=.5*(pa.logsumexp(0)+pa.logsumexp(1))-math.log(n)
  full=(norm-diag[:,0]-(y-.5)*diag[:,1]).mean()
  return .55*loss+.45*full
 if mode=='matched':
  # Independently normalise the two endpoint classes, conditional on their
  # own marginal distributions. Equal outcomes may have different parents.
  same=y[:,None]==y[None,:]
  p=u[:,:,0]+(y[:,None]-.5)*s
  p=p.masked_fill(~same,-1.e4)
  norm=.5*(p.logsumexp(0)+p.logsumexp(1))-same.sum(0).float().log()
  return loss+.43*(norm-p.diagonal()).mean()
 raise ValueError(mode)
def fit(b,d,t,i,q,mode,seed,verify=False):
 torch.manual_seed(seed)
 model=Conditional().cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.09,fused=True)
 traces=[];out={};params={}
 for e in range(1,SCHEDULE[-1]+1):
  model.train()
  for g in opt.param_groups:g['lr']=.0015*min(1.,(23-e)/11.)
  costs=[]
  for j in torch.randperm(len(i),device='cuda').split(320):
   if len(j)<6:continue
   ix=i[j]
   opt.zero_grad(set_to_none=True)
   u=model(d[b.drug[ix]],t[b.protein[ix]])
   loss=objective(mode,u,b.y[ix])
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
   costs.append(loss.detach())
  traces.append(torch.stack(costs).mean())
  if e in SCHEDULE:
   model.eval()
   def predict(q):return model(d[b.drug[q]],t[b.protein[q]],False)
   with torch.no_grad():
    p=predict(q)
    out[mode+'_'+str(e)]=p[:,1].cpu().numpy()
    if e==10:
     out[mode+'_exposure']=p[:,0].cpu().numpy()
     if mode=='conditional':params={k:a.cpu().numpy().copy()for k,a in model.state_dict().items()}
     if verify:
      sel=long([0,3,1,0,2,7]);bs=q[sel]
      a=predict(bs);c=model(d[b.drug[bs]],t[b.protein[bs]]).diagonal(dim1=0,dim2=1).T
      for x in [a,c]:torch.testing.assert_close(x,p[sel],atol=1.e-5,rtol=1.e-4)
      torch.testing.assert_close(predict(bs[:1]),p[:1],atol=1.e-5,rtol=1.e-4)
      if mode=='conditional':
       replica=Conditional().cuda();replica.load_state_dict({k:dev(x)for k,x in params.items()});replica.eval()
       torch.testing.assert_close(replica(d[b.drug[q]],t[b.protein[q]],False),p)
 avg=np.stack([out[mode+'_'+str(e)] for e in SCHEDULE]).mean(0)
 out[mode+'_mean']=avg
 statistics=torch.stack(traces).cpu().numpy()
 assert np.isfinite(statistics).all()and np.isfinite(avg).all()
 return out,params,statistics
def compute(z,b,r,q,seed,k,modes):
 i=long(r);a=seed+k*2731+310417
 d,ld=axis(b.D,b.drug[i],a);t,lt=axis(b.T,b.protein[i],a+1)
 assert not np.intersect1d(z['drug'][q],ld.cpu().numpy()).size
 assert not np.intersect1d(z['t'][q],lt.cpu().numpy()).size
 results={};params={'lig_landmarks':ld.cpu().numpy(),'seq_landmarks':lt.cpu().numpy()};loss=[]
 for mode in modes:
  pred,w,v=fit(b,d,t,i,long(q),mode,a+2,k==0);params.update(w)
  results.update(pred);loss.append(v)
  results['primary_'+mode]=z['primary'][q]+.45*pred[mode+'_mean']
 return results,params,np.stack(loss)
def run(slot,modes,probe=False,code='conditional'):
 name,seed=choose(slot);tag=f'{code}_{name}_{seed}';t=time.time()
 cfg=dict(files={x:sha(ROOT/x)for x in ('conditional_fit18.py','bridge_context18.py','split18.py','manifest.json','CONDITIONAL_PLAN.md')},
  schedule=list(SCHEDULE),seed=seed,modes=modes,torch=str(torch.__version__),tf32=False)
 ident=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 if not probe and (J/(tag+'.json')).exists():assert verified(tag)['config']==cfg;return
 z,h=inputs(name,seed);b=bundle(z,name)
 files=[];collect=dict(primary=z['primary'],static=z['static'])
 for k,r,q in cells(z,seed):
  f=M/'crossed'/tag/f'cell{k}.npz'
  if f.exists()and not probe:
   x=read(f,'r','q','x','names','identity')
   assert x['identity']==ident and np.array_equal(r,x['r'])and np.array_equal(q,x['q'])
   out=dict(zip(x['names'],x['x'].T))
  else:
   out,params,loss=compute(z,b,r,q,seed,k,modes)
   if probe:
    stamp('probe',tag,loss[:,[0,9,19]].round(4),len(params),'seconds',round(time.time()-t,3),
      'memory',torch.cuda.max_memory_allocated()/2**30);return
   save(f,r=r,q=q,x=np.column_stack(list(out.values())),identity=np.array(ident),names=np.asarray(list(out)),loss=loss,**params)
  files.append(f)
  for key,p in out.items():
   if key not in collect:collect[key]=np.full(len(z['y']),np.nan)
   collect[key][q]=p
  stamp(tag,k,len(q),'seconds',round(time.time()-t,2))
 report(z,tag,collect,list(collect),{},files,config=cfg,seed=seed,source=h,seconds=time.time()-t)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--slots',nargs='+',type=int,default=[SLOT])
 p.add_argument('--modes',nargs='+',choices=METHODS,default=METHODS)
 p.add_argument('--probe',action='store_true');p.add_argument('--code',default='conditional')
 a=p.parse_args();assert SCOPE=='publication'
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.54)
 torch.backends.cuda.matmul.allow_tf32=False
 for j in a.slots:run(j,a.modes,a.probe,a.code)
