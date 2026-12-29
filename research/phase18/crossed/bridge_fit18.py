"""Fit the conditional set predictor, keeping each outer cell reproducible."""
from bridge_context18 import *
from bridge_net18 import Bridge,objective
import argparse
FILES=['bridge_context18.py','bridge_net18.py','bridge_fit18.py','split18.py']
SCHEDULE=(3,9,18)
MODES=['signed','response','exposure','contrast','neutral']
def train(b,index,sample,test,epochseed,mode):
 torch.manual_seed(epochseed)
 net=Bridge(mode).cuda()
 optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.12,fused=True)
 def evaluate(h):
  with torch.no_grad():return torch.cat([net(x.float())for x in h.split(384)])
 steps=len(SCHEDULE)
 out={};curves=[];state=None
 batches=176
 for ep in range(1,SCHEDULE[-1]+1):
  net.train()
  for g in optim.param_groups:g['lr']=.00185*min(1.,(20-ep)/9.)
  costs=[]
  for ids in torch.randperm(len(index),device='cuda').split(batches):
   if len(ids)<4:continue
   frame=sample[(ep-1)%len(sample)]
   optim.zero_grad(set_to_none=True)
   scores=net(frame[ids].float())
   ix=index[ids]
   loss=objective(net,scores,b.y[ix],b.drug[ix],b.protein[ix])
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);optim.step()
   costs.append(loss.detach())
  curves.append(torch.stack(costs).mean())
  if ep in SCHEDULE:
   net.eval();a=evaluate(test)
   key=mode+'_'+str(ep)
   out[key]=a.cpu().numpy()
   assert torch.isfinite(a).all()
   if ep==9:
    if mode=='signed':
     # Validate query independence including a duplicate.
     sub=test[long([2,5,2,4])]
     torch.testing.assert_close(evaluate(sub),a[long([2,5,2,4])],atol=2.e-5,rtol=1.e-4)
     torch.testing.assert_close(evaluate(sub[:1]),a[2:3],atol=2.e-5,rtol=1.e-4)
    state={mode+'.'+k:v.detach().cpu().numpy().copy()for k,v in net.state_dict().items()}
 loss=torch.stack(curves).cpu().numpy()
 assert np.isfinite(loss).all()
 return out,state,loss
def configuration(modes):
 return dict(modes=modes,schedule=list(SCHEDULE),design=3,
    files={k:sha(ROOT/k)for k in FILES},engine=sha(paths18_file()))
def paths18_file():
 from paths18 import __file__
 return Path(__file__)
def computed(z,b,r,q,seed,k,modes):
 ix=long(r);s=seed+271*k+9648
 sample,test=episodes(b,z,r,q,s,3)
 out={};params={};history=[]
 for mode in modes:
  p,m,h=train(b,ix,sample,test,s+4483,mode);out.update(p);history.append(h)
  if mode in ('signed','contrast'):params.update(m)
  out[mode+'_mean']=np.stack(list(p.values())).mean(0)
  out['primary_'+mode]=z['primary'][q]+.58*out[mode+'_mean']
 return out,params,np.stack(history)
def run(slot,modes,probe=False,code='bridge'):
 name,seed=choose(slot);tag=f'{code}_{name}_{seed}';t=time.time()
 cfg=configuration(modes);ident=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 if not probe and (J/(tag+'.json')).exists():assert verified(tag)['config']==cfg;return
 z,h=inputs(name,seed);b=bundle(z,name)
 files=[];collect=dict(primary=z['primary'],static=z['static'])
 for k,r,q in cells(z,seed):
  f=M/'crossed'/tag/f'cell{k}.npz'
  if f.exists() and not probe:
   x=read(f,'r','q','x','names','identity')
   assert x['identity']==ident and np.array_equal(r,x['r'])and np.array_equal(q,x['q'])
   out=dict(zip(x['names'],x['x'].T))
  else:
   out,params,loss= computed(z,b,r,q,seed,k,modes)
   if not probe:save(f,r=r,q=q,identity=ident,x=np.column_stack(list(out.values())),names=np.array(list(out)),loss=loss,**params)
   else:
    stamp('probe',name,seed,loss[:,[0,8,17]].round(4),len(params),'seconds',round(time.time()-t,3),
       'memory',torch.cuda.max_memory_allocated()/2**30)
    return
  files.append(f)
  for key,a in out.items():
   if key not in collect:collect[key]=np.full(len(z['y']),np.nan)
   collect[key][q]=a
  stamp(tag,k,len(q),'seconds',round(time.time()-t,2))
 report(z,tag,collect,list(collect),{},files,config=cfg,seed=seed,source=h,seconds=time.time()-t)
def setup():
 assert SCOPE=='publication'
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.59)
 torch.backends.cuda.matmul.allow_tf32=False
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--slots',nargs='+',type=int,default=[SLOT])
 p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
 p.add_argument('--probe',action='store_true');p.add_argument('--code',default='bridge')
 a=p.parse_args();setup()
 for j in a.slots:run(j,a.modes,a.probe,a.code)
