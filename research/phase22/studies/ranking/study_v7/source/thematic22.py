"""Run one documentary-theme model and persist withheld molecule predictions on CX3."""
from themes22 import *
import copy
def build(name):
 common=dict(seed=751101,epochs=25,batch=768,rate=.0018,power=.16,
       theme=1.,bio='aligned',stats=[6,14,25],net={})
 variant=dict(regular={},omitted=dict(bio='none'),shuffle=dict(bio='shuffle'),molecular=dict(theme=0.),
      deeper=dict(seed=751139,power=.32,theme=1.6,net=dict(width=1024,lanes=256,rank=256,layers=5,drop=.31)),
      broad=dict(seed=751207,power=0.,theme=.6,net=dict(width=1024,lanes=224,rank=224,layers=2,drop=.32)))
 common.update(variant[name])
 return NS(name=name,**common)
def atomic(p,fn):
 t=p.with_suffix(p.suffix+'.tmp')
 with t.open('wb')as f:fn(f)
 t.replace(p)
def record(p,z):
 raw=json.dumps(z,sort_keys=True,indent=1,allow_nan=False).encode()+b'\n'
 atomic(p,lambda f:f.write(raw))
@torch.no_grad()
def score(model,b,features):
 model.eval()
 predictions=[]
 for segment in b.query.split(512):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   r,a,d,c,p,_=model(segment,features,b.sign)
  pred=torch.stack([F.log_softmax(s,1)for s in (r,a,d)]+[c,p],-1)
  assert pred.isfinite().all();predictions.append(pred.half().cpu())
 return torch.cat(predictions).numpy()
def menus(y):
 r,a,d,c,p=np.moveaxis(y,-1,0);sign=-np.logaddexp(0.,-c)
 return dict(authored=d,direct=a,pair=r+sign,combined=.48*a+.29*r+.23*d+.42*sign,
             program=.6*d+.4*r+.75*sign+.12*p)
def light(array,eligible):
 out={}
 for name,value in menus(array.astype('f')).items():
  ids=np.argpartition(-value,24,axis=1)[:,:24]
  rank=np.argsort(-np.take_along_axis(value,ids,1),axis=1,kind='stable')
  keep=np.take_along_axis(ids,rank,1)
  out[name]=eligible[keep]
  out[name+'_score']=np.take_along_axis(value,keep,1).astype('f2')
  if name=='combined':
   out['evidence']=np.take_along_axis(array,keep[:,:,None],1)
 return out
def fit(cfg,u,b,folder):
 start=time.monotonic()
 folder.mkdir(exist_ok=True)
 torch.manual_seed(cfg.seed)
 net=Themes(**cfg.net).to('cuda')
 avg=copy.deepcopy(net).requires_grad_(False).eval()
 pars=sum(p.numel()for p in net.parameters())
 opt=torch.optim.AdamW(net.parameters(),lr=cfg.rate,weight_decay=.033,fused=True)
 step=math.ceil(u.n/cfg.batch)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,cfg.rate,epochs=cfg.epochs,steps_per_epoch=step,pct_start=.12,
              anneal_strategy='cos',div_factor=5.,final_div_factor=10.)
 mapping=np.arange(S)
 if cfg.bio=='shuffle':
  row=np.argsort(u.frequency)
  rng=np.random.default_rng(197919)
  for band in np.array_split(row,21):mapping[band]=rng.permutation(band)
 features=b.material[mapping.copy()]
 if cfg.bio=='none':features=features*0.
 run=dict(spec=vars(cfg),parameters=pars,input=u.info,source=dict(packet=PROFILE,ligands=LIGAND,filter=FILTER),
       molecular=digest(u.query),program=os.environ['REL'],torch=torch.__version__,card=torch.cuda.get_device_name(),
       mapping=digest(mapping),study='historical-dated-C-P23',predictions={},epochs=[])
 params=list(net.parameters());ema=list(avg.parameters());ix=0
 log('fit',vars(cfg),pars,features.shape,b.bank.shape)
 for e in range(1,cfg.epochs+1):
  net.train();ls=[]
  for rows in torch.randperm(u.n,device='cuda').split(cfg.batch):
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    pred=net(b.bank[rows],features,b.sign)
    loss,parts=task(pred,b,rows,cfg.power,cfg.theme)
   loss.backward()
   norm=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
   opt.step();sch.step()
   ix+=1
   with torch.no_grad():
    if ix%4==0:torch._foreach_lerp_(ema,params,max(.025,4./ix))
   ls.append(torch.cat([loss.detach()[None],parts.detach(),norm[None]]))
  summary=torch.stack(ls).mean(0).tolist()
  assert np.isfinite(summary).all()
  hist=dict(epoch=e,progress=summary,wall=round(time.monotonic()-start,1),peak=int(torch.cuda.max_memory_allocated()//1048576))
  log(cfg.name,hist);run['epochs'].append(hist)
  if e in cfg.stats:
   tag=folder/f'e{e}';files={}
   checkpoint=dict(config=vars(cfg),mapping=mapping,model=avg.state_dict(),protein=features,sign=b.sign,eligible=u.eligible,epoch=e)
   path=tag.with_suffix('.pt')
   atomic(path,lambda f:torch.save(checkpoint,f));files[path.name]=sha(path)
   val=score(avg,b,features)
   path=tag.with_suffix('.npy')
   atomic(path,lambda f:np.save(f,val));files[path.name]=sha(path)
   slim=light(val,u.eligible)
   path=tag.with_suffix('.npz')
   atomic(path,lambda f:np.savez_compressed(f,**slim));files[path.name]=sha(path)
   run['predictions'][str(e)]=files
   del val,slim;gc.collect()
  record(folder/'training.json',run)
 record(folder/'complete.json',run)
 log('done',cfg.name)
def main():
 torch.set_float32_matmul_precision('high')
 torch.set_num_threads(min(6,int(os.environ['THREADS'])))
 root=Path(os.environ['XVIII'])/'inputs/fixed';work=Path(os.environ['WORK'])
 output=Path(os.environ['XXII'])/'results/ranking/themes'/os.environ['UNIT'];output.mkdir(exist_ok=True,parents=True)
 hist=history(root/'direction18.npz',root/'series_wide.npz')
 log('loaded',hist.info)
 measured=work/'phase17/input/measured.npy';assert sha(measured)==LIGAND
 fp=np.load(measured,mmap_mode='r');assert fp.shape==(658360,5,256)and fp.dtype==np.uint8
 b=store(hist,'cuda')
 b.bank=push(fp[hist.lig],torch.uint8,'cuda')
 for name in sys.argv[1:]:
  path=output/name
  if (path/'complete.json').is_file():continue
  torch.cuda.reset_peak_memory_stats()
  fit(build(name),hist,b,path)
  gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
