"""Component training, 20,429-way inference and portable recipe generation."""
from pathnet18 import *
from pred18 import Collector

def kernel_tensor(model,bank,d,cols,dev,step=288,store_dtype=None):
 store_dtype=store_dtype or(torch.float16 if dev=='cuda'else torch.float32)
 K0=torch.empty(model.heads,len(d),bank.n,device=dev,dtype=store_dtype)
 ix=torch.as_tensor(cols,device=dev)
 for j,v in bank.edges(d,np.arange(bank.n),step):
  for lo in range(0,v.shape[1],96):
   e=v[:,lo:lo+96].index_select(2,ix)
   v0=model.kernel(e)
   K0[:,:,j+lo:j+lo+v0.shape[2]]=v0
 assert torch.isfinite(K0).all()
 return K0
@torch.inference_mode()
def scoring(net,idx,feat,kernel,device,cap=64):
 net.eval()
 for s in range(0,len(idx),cap):
  ix=torch.as_tensor(idx[s:s+cap],device=device,dtype=torch.long)
  x=torch.as_tensor(feat[s:s+cap],device=device,dtype=torch.float)
  u=net.donor(x,ix,kernel.shape[1])
  with autocast(device):
   sc=net.project(u,kernel)
  if not torch.isfinite(sc).all():raise ArithmeticError('nonfinite path scores')
  yield s,sc
@torch.inference_mode()
def distribution(net,states,kernel,device):
 # Standardize by expected retrieval scores from internal pseudo-queries.
 # The features of actual evaluation queries never determine the transform.
 C=kernel.shape[2];acc=torch.zeros(2,3,C,dtype=torch.float64,device=device)
 rng=np.random.default_rng(69261);n=0
 for arm in states:
  idx=rng.choice(arm['train'],size=min(len(arm['train']),256),replace=False)
  x=arm['votes'][idx]
  lib=torch.as_tensor(arm['donors'],device=device,dtype=torch.long)
  d=lib[arm['index'][idx].long()]
  for _,y in scoring(net,d,x,kernel,device):
   acc[0]+=y.double().sum(1);acc[1]+=y.square().double().sum(1);n+=y.shape[1]
 mean=acc[0]/n;sd=(acc[1]/n-mean.square()).clip(.01).sqrt()
 return mean.float().cpu(),sd.float().cpu(),n
def lanes(raw,mean,sd,cfg):
 assoc,active,sign=raw
 if not cfg['signs']:
  active=assoc;sign=assoc*0.
 ref=.52*assoc+active+.34*sign
 mu=.52*mean[0]+mean[1]+.34*mean[2]if cfg['signs']else 1.52*mean[0]
 scale=.52*sd[0]+sd[1]+.34*sd[2]if cfg['signs']else 1.52*sd[0]
 uplift=(ref-mu[None,:])/(.6+scale[None,:].sqrt())
 return dict(exposure=assoc,active=active,response=sign,mixed=ref,residual=uplift,robust=.52*ref+.48*uplift)
def portable(meta,cfg,state,center,spread):
 return dict(meta=json.dumps(meta,sort_keys=True),cfg=cfg,state={k:v.detach().cpu()for k,v in state.items()},center=center,spread=spread)
def recover(data,dev,expected):
 meta=json.loads(data['meta'])
 assert meta==expected
 model=ReceptorPaths(data['cfg'],len(meta['channels'])).to(dev)
 model.load_state_dict(data['state'])
 return model.eval()
def manifest(p,bank,cols,fit,a,settings,meta):
 return dict(fit=fit,source=identity(p),registry=str(axis()['axis_sha256']),n=len(axis()['acc']),biological=bank.identity,
     channels=[bank.names[i]for i in cols],observations=len(p['label']),donors=a['d'].tolist(),
     evidence_fields=FEATURES,train=meta,
     code={k:sha(Path(__file__).with_name(k+'.py'))for k in ('pathrun18','pathnet18','pathvotes18','episodic18','linkspace18')})
def predict_panel(p,tag,net,kernel,cfg,mean,sd,dev,which,store=True):
 idx,v=external(p)
 assert np.array_equal(np.unique(p['target']),np.unique(p['target'])[np.arange(kernel.shape[1])])
 collectors={k:Collector(p,tag+'_'+k)for k in which}
 for row,raw in scoring(net,idx,v,kernel,dev,cap=96):
  z=lanes(raw,mean,sd,cfg)
  for k,col in collectors.items():col.add(row,z[k])
  if row%6144==0:stamp('project',tag,p['name'],row)
 if not store:return collectors
 rows=[];paths=[]
 for col in collectors.values():
  path,me=col.finish(O/'paths'/p['name'],details=True)
  paths.append(path);rows.append(me)
 return paths,rows

def run(fit,tag,cfg,core=False,source=None,device='cuda'):
 job=tag+'_'+fit;root=M/'paths'/job
 if (J/(job+'.json')).is_file():
  assert verified(job)['config']==cfg;stamp('already complete',job);return
 set_seed(cfg['seed']);start=time.time();ps=selected(fit);p=ps[0]
 a=design(p);d=a['d']
 stamp('loading',fit,tag,'observations',len(p['tr']),'proteins',len(d))
 bank=source if source is not None else LinkSpace(device)
 edge=bank.matrix(d,d);cols=chosen_features(bank.names,cfg['view'])
 e=edge.index_select(2,torch.tensor(cols,device=device))
 del edge
 net=ReceptorPaths(cfg,len(cols),e).to(device)
 states,meta=all_episodes(fit,p,a,e,cfg,device)
 spec=manifest(p,bank,cols,fit,a,cfg,meta)
 stamp('assembled',len(states),round(time.time()-start,2),'s','MiB',torch.cuda.max_memory_allocated()/2**20)
 del e
 hist=fit_operator(root,cfg,net,states,spec,device)
 files=[root/'history.tsv']+sorted(root.glob('epoch*.pt'))
 assert hist[-1]['epoch']==cfg['epochs']
 with torch.inference_mode():
  kernel=kernel_tensor(net,bank,d,cols,device)
  mean,sd,n=distribution(net,states,kernel,device)
  del states
  dest=root/'model.pt'
  bundle=portable(spec,cfg,net.state_dict(),mean,sd)
  dump_pt(dest,bundle)
  files.append(dest)
  loaded=torch.load(dest,map_location='cpu',weights_only=True)
  other=recover(loaded,device,spec)
  assert all(torch.equal(t,other.state_dict()[k])for k,t in net.state_dict().items())
  pri=root/'evidence.json'
  write(pri,dict(identity=spec,scaling_queries=n,weights=sha(dest),cfg=cfg,source_files=bank.sources))
  files.append(pri)
  stamp('kernel',tuple(kernel.shape),'training normalizers',n,mean.mean().item(),sd.mean().item())
  if cfg['signs']:which=['mixed','residual','robust']if core else ['exposure','active','response','mixed','residual','robust']
  else:which=['mixed','residual']
  rows=[]
  for v in ps:
   assert np.array_equal(d,np.unique(v['target']))and identity(v)==identity(p)
   paths,me=predict_panel(v,tag,other,kernel,cfg,mean.to(device),sd.to(device),device,which)
   files.extend(paths);rows.extend(me)
  f=F/'paths'/(job+'.tsv');table(f,rows);files.append(f)
  done(job,files,fit=fit,config=cfg,model_sha=sha(dest),n_parameters=sum(v.numel()for v in net.parameters()),
       axis=spec['registry'],inputs=spec['source'],duration_s=time.time()-start,peak=torch.cuda.max_memory_allocated(),
       names={v['name']:groupcheck(v)for v in ps})
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--fit',choices=NAMES);ap.add_argument('--view',default='complete')
 ap.add_argument('--seed',type=int,default=91507);ap.add_argument('--epochs',type=int,default=32)
 ap.add_argument('--profile',choices=['normal','unsigned','family','sequence','focus','wide','balanced'],default='normal')
 ap.add_argument('--core',action='store_true')
 a=ap.parse_args();torch.set_num_threads(TH);torch.set_float32_matmul_precision('highest')
 profile=dict(normal={},unsigned=dict(signs=False),family=dict(episode='family'),sequence=dict(episode='sequence'),
  focus=dict(dual=.51,prior=.62,condition=1.15),wide=dict(heads=20,width=80,drop=.17,dual=.34,lr=.0013),
  balanced=dict(balance=.5,dual=.42,condition=1.,prior=.55))
 cfg=recipe(a.view,a.seed,epochs=a.epochs,**profile[a.profile])
 tag='p_'+a.view+'_'+a.profile+'_'+str(a.seed)
 run(a.fit or NAMES[SLOT-1],tag,cfg,a.core)
if __name__=='__main__':main()
