"""Dated direct historical site learning. CPU or GPU. Fixed development controls."""
from study import *
from learning import Conditional,config,terms,MODES
from contextlib import nullcontext
import argparse,math
BATCH=128
def tensor(x,device):
 x=np.ascontiguousarray(x)
 return torch.as_tensor(x,device=device,dtype=torch.long if x.dtype.kind in 'iu'else None)
def prepare(st,device):
 pack={k:tensor(v,device)for k,v in st['data'].items()}
 count=torch.bincount(pack['d']).float()
 assert (count>0).all()and len(count)==len(st['donors'])
 weight=(count.mean()/count).pow(.32).clamp(.25,3.0)
 pack['sample_w']=weight/(weight*count).sum()*count.sum()
 pack['visit_prior']=.35*(count/count.mean()).log()
 return pack
def store(path,x):
 f=tmp(path);torch.save(x,f);f.replace(path)
def verify_slot(model,data,prot):
 n=min(64,len(data['x']));idx=torch.arange(n,device=data['x'].device)
 model.eval()
 with torch.no_grad():
  v=model.query(data['chemical'][data['x'][idx]]);y=model.proteins(*prot)
  batch=model.matrix(v,y)
  point,_=model.paired(v,y,data['d'][idx])
  delta=(batch[:,idx,data['d'][idx]].T-point).abs().max().item()
  assert delta<.00012 and torch.isfinite(batch).all(),delta
 model.train()
 return delta
def train(cfg,st,rec,folder,spec,device,pilot):
 model=Conditional(cfg).to(device)
 parameters=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['decay'],fused=(device=='cuda'))
 data=prepare(st,device);train=st['donors']
 prot=[tensor(rec[k][train],device)for k in ('whole','reg','good','prior')]
 stamp('pointwise/matrix agreement',verify_slot(model,data,prot))
 epochs=cfg['epochs'];batch=cfg['batch'];history=[]
 n=len(data['x']);steps=math.ceil(n/batch)
 scheduler=torch.optim.lr_scheduler.OneCycleLR(parameters,max_lr=cfg['lr'],total_steps=epochs*steps,pct_start=.10,final_div_factor=20.)
 checkpoint=folder/'latest.pt'
 if checkpoint.exists()and not pilot:
  a=torch.load(checkpoint,weights_only=True,map_location='cpu')
  assert a['spec']==spec
  model.load_state_dict(a['model']);parameters.load_state_dict(a['opt']);scheduler.load_state_dict(a['lr'])
  history=a['history'];torch.set_rng_state(a['rng'])
  if device=='cuda':torch.cuda.set_rng_state(a['gpu'])
  stamp('resuming completed epochs',len(history))
 for epoch in range(len(history),epochs):
  tic=time.perf_counter();model.train()
  draws=torch.Generator(device=device).manual_seed(cfg['seed']+197831*(epoch+1))
  order=torch.randperm(n,device=device,generator=draws);trace=[]
  for j in range(0,n,batch):
   if pilot and j>=batch*(8 if device=='cuda'else 2):break
   parameters.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16)if device=='cuda'else nullcontext():
    receptor=model.proteins(*prot)
    loss,parts=terms(model,receptor,data,order[j:j+batch],max(32,batch//6),draws)
   loss.backward()
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.5,error_if_nonfinite=True)
   parameters.step();scheduler.step();trace.append(torch.cat([parts,norm.detach().view(1)]))
  stats=torch.stack(trace).float().mean(0).cpu().tolist()
  assert all(math.isfinite(x)for x in stats)
  trace_time=time.perf_counter()-tic
  rec0=dict(epoch=epoch+1,steps=len(trace),seconds=trace_time,
      **dict(zip(['loss','retrieval','binary','potency','matched','assay','site','grad'],stats)))
  history.append(rec0)
  peak=round(torch.cuda.max_memory_allocated()/2**20)if device=='cuda'else 0
  stamp('epoch',epoch+1,'of',epochs,'loss',round(stats[0],4),'sec',round(trace_time,2),'projected epoch sec',round(trace_time/len(trace)*steps,1),'MiB',peak)
  if pilot:break
  table(folder/'history.tsv',history)
  store(checkpoint,dict(model=model.state_dict(),opt=parameters.state_dict(),lr=scheduler.state_dict(),
      history=history,rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()if device=='cuda'else None,spec=spec))
  if (epoch+1)in (4,8)and epoch+1<epochs:
   store(folder/f'epoch{epoch+1}.pt',dict(model=model.state_dict(),spec=spec,epoch=epoch+1))
 return model.eval(),history
def rank(a,k):
 # Largest finite value first, with equal scores ordered by row index.
 h=a.contiguous().view(torch.int32).to(torch.int64)
 keys=torch.where(h>=0,h,-2147483648-h)
 ids=torch.arange(a.shape[1],device=a.device,dtype=torch.int64)
 key=(keys<<16)+(32767-ids[None])
 return (32767-(key.topk(k,dim=1,sorted=True).values&65535)).short()
def channels(pred):
 vis,activity=pred.unbind(0)
 return torch.stack([vis,activity,vis+.85*activity])
@torch.inference_mode()
def calibration(model,st,rec,device,pilot):
 offset=[]
 r0=[tensor(rec[k],device)for k in ('whole','reg','good','prior')]
 pr=model.proteins(*r0)
 n=96 if pilot else 1024
 idx=np.random.default_rng(411867).choice(len(st['lig']),size=n,replace=False)
 x=tensor(st['data']['chemical'][idx],device)
 for i in range(0,len(idx),BATCH):
  pred=model.matrix(model.query(x[i:i+BATCH]),pr)
  offset.append(channels(pred))
 y=torch.cat(offset,1);mu=y.mean(1);sd=y.std(1).clip(.30)
 assert torch.isfinite(mu).all()and torch.isfinite(sd).all()
 return pr,mu,sd,idx
def lanes(y,mu,sd):
 scores=channels(y)
 z=((scores-mu[:,None])/sd[:,None]).clip(-10.,10.)
 return dict(balanced=.55*z[0]+.55*z[1]+.45*z[2],raw=scores[2],exposure=z[0],response=z[1])
@torch.inference_mode()
def infer(model,st,p,pr,mu,sd,path,device,pilot):
 chem,used=queries(p,st['mu'],st['std']);count=min(len(chem),192)if pilot else len(chem)
 allowed=np.ones(len(axis()['acc']),bool);allowed[np.unique(p['target'])]=False
 eligible=tensor(allowed,device)
 assert allowed[p['hold']].all()
 n=len(allowed)
 results={k:np.empty((count,184 if k=='balanced'else 12),'i2')for k in ('balanced','raw','response','exposure','mixed')}
 start=time.perf_counter();probe=0.
 for j in range(0,count,BATCH):
  sl=slice(j,min(j+BATCH,count));x=tensor(chem[sl],device)
  pred=model.matrix(model.query(x),pr)
  assert torch.isfinite(pred).all()
  out=lanes(pred,mu,sd)
  if j==0:
   solo=model.matrix(model.query(x[:1]),pr)
   probe=float((pred[:,:1]-solo).abs().max().cpu())
   assert probe<1.e-4,probe
   sample=out['balanced'][0].cpu().numpy()
   reference=np.lexsort((np.arange(n),-sample));ref=reference[allowed[reference]][:184]
  results['mixed'][sl]=rank(out['balanced'],12).cpu().numpy()
  for name,y in out.items():
   masked=torch.where(eligible[None],y,-1.e6)
   results[name][sl]=rank(masked,results[name].shape[1]).cpu().numpy()
  if j==0:np.testing.assert_array_equal(results['balanced'][0],ref)
  if j and j%16384==0:stamp('scoring',p['name'],j,time.perf_counter()-start)
 for k,v in results.items():
  assert not np.any(np.diff(np.sort(v,1),axis=1)==0)and v.min()>=0 and v.max()<n
  if k!='mixed':assert np.all(allowed[v])
 meta=dict(panel=p['name'],count=count,chemical=used,origin_sha=vector_hash(p['query_origin']),bank=identity(p),seconds=time.perf_counter()-start,singleton=float(probe))
 if not pilot:
  # The signed evaluation reference is recorded only after all ranking.
  ref=groupcheck(p)
  t=tmp(path)
  with t.open('wb')as f:np.savez_compressed(f,**results,axis_sha256=AXIS,bank_sha=identity(p),panel=p['name'],source_sha=ref,
       query_origin=p['query_origin'],guard=SAFE)
  t.replace(path)
 stamp('scores',p['name'],count,round(meta['seconds'],2),'s',probe)
 return meta
def launch(fit,mode,seed,epochs,device,pilot,batch,release):
 tic=time.perf_counter()
 torch.manual_seed(seed);np.random.seed(seed)
 cfg=config(mode,seed,epochs,batch=batch)
 folder=ARCHIVE/release/(fit+'_'+mode+'_'+str(seed));receipt=folder/'committed.json'
 code=[Path(__file__),HERE/'learning.py',HERE/'study.py']
 source={p.name:sha(p)for p in code}
 if not pilot and receipt.exists():
  h=load(receipt);assert h['source']==source and h['cfg']==cfg
  for k,v in h['files'].items():assert sha(folder/k)==v
  stamp('already complete',folder.name);return
 if device=='cuda':
  torch.cuda.reset_peak_memory_stats()
  assert torch.cuda.is_bf16_supported()
 stamp('building',fit,mode,seed,release,device,'pilot'if pilot else'training')
 st=tissue(fit);rec,scales=receptors(st,mode)
 hashes={str(p.name):sha(p)for p in [GEO,WHOLE,CAV,NULL if mode=='random'else F/'axis.npz']}
 info=dict(cfg=cfg,bank=st['stats'],source=source,inputs=hashes,release=release,torch=str(torch.__version__),device=device)
 spec=json.dumps(info,sort_keys=True,separators=(',',':'),allow_nan=False)
 stamp('fitted roster',st['stats']['n'],st['stats']['n_donors'],st['stats']['teachers'],round(time.perf_counter()-tic,1))
 if not pilot:
  folder.mkdir(parents=True,exist_ok=True);basis=folder/'basis.json'
  if basis.is_file():assert load(basis)==info
  else:write(basis,info)
 model,history=train(cfg,st,rec,folder,spec,device,pilot)
 assert pilot or len(history)==epochs
 gc.collect()
 if device=='cuda':torch.cuda.empty_cache()
 pr,mu,sd,idx=calibration(model,st,rec,device,pilot)
 if not pilot:
  dest=folder/'model.pt'
  store(dest,dict(spec=spec,epoch=epochs,model=model.state_dict(),mu=mu,sd=sd,chemical_mu=tensor(st['mu'],'cpu'),chemical_sd=tensor(st['std'],'cpu'),
     reference=tensor(st['lig'][idx],'cpu'),donors=tensor(st['donors'],'cpu'),support=tensor(np.unique(st['panels'][0]['target']),'cpu'),
     scales={k:[tensor(x,'cpu')for x in vals]for k,vals in scales.items()}))
  proof=torch.load(dest,weights_only=True,map_location=device)
  assert proof['epoch']==epochs and proof['spec']==spec and all(torch.equal(proof['model'][k],v)for k,v in model.state_dict().items())
 out=[]
 for p in st['panels']:
  out.append(infer(model,st,p,pr,mu,sd,folder/(p['name']+'.npz'),device,pilot))
  if pilot:break
 vram=int(torch.cuda.max_memory_reserved()/2**20)if device=='cuda'else 0
 if not pilot:
  expected=['basis.json','history.tsv','latest.pt','model.pt',*[p['name']+'.npz'for p in st['panels']],*[f'epoch{j}.pt'for j in (4,8)if j<epochs]]
  write(receipt,dict(**info,wall=time.perf_counter()-tic,peak_reserved_MiB=vram,panels=out,files={k:sha(folder/k)for k in expected}))
 stamp('pilot completed'if pilot else'committed',folder.name,round(time.perf_counter()-tic,2),'s',vram,'MiB')
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--fit',choices=FITS,nargs='+',required=True)
 parser.add_argument('--mode',choices=MODES,nargs='+',required=True)
 parser.add_argument('--seed',type=int,default=81471);parser.add_argument('--epochs',type=int,default=12)
 parser.add_argument('--batch',type=int,default=768);parser.add_argument('--pilot',action='store_true')
 parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
 parser.add_argument('--release',default='pocket01');args=parser.parse_args()
 assert args.release.isalnum()and 1<=args.epochs<=160 and 32<=args.batch<=2048
 torch.set_num_threads(int(os.getenv('THREADS','2')))
 if args.device=='cuda':
  assert torch.cuda.is_available()
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  limit=float(os.getenv('AIGIS_DIRECT_GPU_GIB','12'))
  torch.cuda.set_per_process_memory_fraction(min(.92,limit*2**30/torch.cuda.get_device_properties(0).total_memory))
 for fit in args.fit:
  for mode in args.mode:
   launch(fit,mode,args.seed,args.epochs,args.device,args.pilot,args.batch,args.release)
   gc.collect()
   if args.device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':main()

