"""Fit approved-drug response variants on the historical training ledger only."""
from response_head19 import *
import argparse
from numpy.random import default_rng
MODEL=A/'phase19_2026-12-26/models/approved01'
STUDY=DEST/'fits'
CODE=['APPROVED_RESPONSE.md','RESPONSE_MODEL.md','response_source19.py','response_basis19.py','response_design19.py','response_head19.py','response_train19.py']
QUERY='acdd81114045ce3c259a9010c9ac27c6c9a78ba7d48120b34f8d302248f1509d'
def find_queries():
 # Load only molecular identity, multiplicity and positional indices. The public
 # comparator's primary selector addresses the unique-match roster, not the all-match table.
 assert sha(M/'matched.tsv')==QUERY and sha(D/'queries.npz')==FILES[D/'queries.npz']
 q=np.loadtxt(M/'matched.tsv',delimiter='\t',skiprows=1,usecols=(0,16,17),dtype=np.int32)
 names=np.loadtxt(M/'matched.tsv',delimiter='\t',skiprows=1,usecols=(2,),dtype='S14')
 np.testing.assert_array_equal(q[:,2],np.arange(len(q)))
 np.testing.assert_array_equal(np.load(D/'queries.npz')['key'][q[:,0]],names)
 unique=np.flatnonzero(q[:,1]==1)
 ix=np.load(M/'atlas/join.npz')['query']
 assert len(q)==779 and len(unique)==593 and max(ix)<len(unique)
 selected=q[unique[ix],0].astype('i8')
 assert len(np.unique(selected))==573 and len(selected)==573 and min(selected)>=0 and max(selected)<Q
 return selected
def tensor(a,d):return torch.as_tensor(np.ascontiguousarray(a),device=d)
def write(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.draft'+str(os.getpid()));torch.save(obj,tmp);tmp.replace(p)
def digest(scores):
 return hashlib.sha256(np.ascontiguousarray(scores,dtype='<f4').tobytes()).hexdigest()
def spec(z,arm,seed):
 return dict(model=arm,strict=z.strict,seed=seed,design={f:sha(HERE/f)for f in CODE},training=KEY,axis=AXES,
  cohort=QUERY,schedule=STEPS,weights=AVERAGE,batch=BATCH,extra=PAIRS,features=z.inputs,samples=z.n,
  response=len(z.attrs),paired=len(z.contrast),reversals=len(z.reverse),torch=str(torch.__version__))
@torch.no_grad()
def issue(net,q,check=True):
 net.eval()
 result=torch.cat([net.issue(k)for k in q.split(96)])
 assert result.shape==(len(q),11,T)and torch.isfinite(result).all()
 delta=0.
 if check:
  ids=[0,9,len(q)-1,4,9]
  small=net.issue(q[ids])
  one=torch.cat([net.issue(q[i:i+1])for i in ids])
  delta=max(float((x-result[ids]).abs().max())for x in [small,one])
  assert delta<.002,delta
  assert result[:,7:].min()>.125 and result[:,7:].max()<=1.311
 return result.cpu().numpy(),delta
def replay(z,rel,arm,root,record,device):
 # Re-evaluate every stored checkpoint and require the four checked predictions.
 response=np.zeros((len(z.idx),11,T),dtype='d')
 net=Predictor(z.mean,rel,z.support,arm).to(device)
 for epoch,w in zip(STEPS,AVERAGE):
  tag=record[str(epoch)]
  path=root/f'e{epoch}.pt'
  assert sha(path)==tag['sha']
  checkpoint=torch.load(path,weights_only=True,map_location='cpu')
  assert checkpoint['epoch']==epoch
  net.load_state_dict(checkpoint['model']);del checkpoint
  score,error=issue(net,z.probes)
  assert digest(score)==tag['digest']
  response+=w*score.astype('d')
 assert np.isfinite(response).all()
 return response.astype('f')
def history(z,d,mini):
 # Fully shuffled, no replacement for supervision. Additional comparison rows
 # resampled with controlled supervision in the contrast arm.
 z.idx=find_queries()
 z.probes=tensor(z.query[z.idx if not mini else z.idx[:20]],d)
 if mini:z.idx=z.idx[:20]
 z.mean=centres(tensor(z.x[::17],'cpu'))
 z.fp=tensor(z.x,d);del z.x
 z.measures=tensor(z.mass,d);z.sites=tensor(z.attrs,d)
 return z
def batch(z,order,size,steps,rng,d,extra):
 p=z.ptr[order];n=z.ptr[order+1]-p
 loc=np.repeat(np.arange(len(order)),n)
 pos=p[loc]+np.arange(len(loc))-(n.cumsum()-n)[loc]
 assert np.all(pos>=p[loc])and np.all(pos<z.ptr[order[loc]+1])
 if len(order)==z.n:assert len(pos)==len(z.attrs)
 seg=np.searchsorted(loc,np.arange(0,len(order)+size,size))
 ids=tensor(pos,d);a=z.sites[ids];w=z.measures[ids];ix=tensor(loc%size,d)
 pairs=z.contrast[rng.integers(len(z.contrast),size=(steps,extra))]
 cross=z.reverse[rng.integers(len(z.reverse),size=(steps,extra))]
 pair=tensor(pairs[:,:,1:][:,:,[1,2,0]],d)
 rect=tensor(cross[:,:,2:][:,:,[1,2,0]],d)
 indices=np.column_stack((pairs[:,:,0],cross[:,:,0],cross[:,:,1]))
 v=tensor(indices,d);main=tensor(order,d)
 for j,queries in enumerate(main.split(size)):
  l,r=seg[j:j+2];features=z.fp[torch.cat((queries,v[j]))]
  yield features,len(queries),(ix[l:r],a[l:r].T,w[l:r].T),(pair[j].T,rect[j].T)
def train(z,arm,seed,mini,device):
 assert z.strict==(arm=='strict')
 name=f'{arm}_{seed}';path=STUDY/name;root=MODEL/name
 marker=path/'signed.json'
 design=spec(z,arm,seed)
 if not mini and marker.exists():
  r=json.loads(marker.read_text());assert design==r['spec']
  assert sha(path/'forecast.npz')==r['prediction']
  for epoch,s in r['models'].items():assert sha(root/f'e{epoch}.pt')==s['sha']
  say('REUSE',name,sha(marker));return
 tic=time.time();torch.manual_seed(seed)
 rel=basis(z,arm);net=Predictor(z.mean,rel,z.support,arm).to(device)
 n=256 if mini else z.n
 size=64 if mini else BATCH;extra=8 if mini else PAIRS
 epochs=2 if mini else STEPS[-1];steps=math.ceil(n/size)
 opt=torch.optim.AdamW(net.parameters(),lr=.00165,weight_decay=.027,fused=device=='cuda')
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00165,epochs=epochs,steps_per_epoch=steps,pct_start=.35 if mini else .135,div_factor=9,final_div_factor=22.)
 log=[];ledger={};resume=root/'state.pt'
 if not mini and resume.exists():
  a=torch.load(resume,weights_only=True,map_location='cpu')
  assert a['spec']==design
  net.load_state_dict(a['model']);opt.load_state_dict(a['optimizer']);sched.load_state_dict(a['schedule'])
  log=a['history'];ledger=a['ledger'];del a
  for step,r in ledger.items():assert sha(root/f'e{step}.pt')==r['sha']
  say('CONTINUE',name,len(log))
 for epoch in range(len(log)+1,epochs+1):
  rng=default_rng(seed+epoch*193);torch.manual_seed(seed+epoch*193)
  order=rng.permutation(z.n).astype('i8')[:n]
  history=torch.zeros(9,device=device)
  net.train()
  for step,(x,base,rows,pairs)in enumerate(batch(z,order,size,steps,rng,device,extra)):
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):pred=net(x)
   value,terms=net.loss(pred,base,rows,pairs)
   value.backward()
   grad=nn.utils.clip_grad_norm_(net.parameters(),4.,error_if_nonfinite=False)
   opt.step();sched.step()
   history[:8]+=terms;history[8]+=grad
   if epoch==1 and step in (0,59):say('INITIAL',name,step,float(value.detach()))
  arr=(history/steps).cpu().numpy()
  assert np.isfinite(arr).all()and (arr[[0,1,2,3,5,6,7,8]]>=0).all() and step+1==steps
  elapsed=round(time.time()-tic,3)
  log.append(dict(epoch=epoch,elapsed=elapsed,order=hashlib.sha256(order.tobytes()).hexdigest(),curves=arr.tolist()))
  say('EPOCH',name,epoch,elapsed,[round(float(v),5)for v in arr],int(torch.cuda.max_memory_allocated()/2**20)if device=='cuda'else 0)
  if mini:continue
  if epoch in STEPS:
   forecast,gap=issue(net,z.probes)
   f=root/f'e{epoch}.pt'
   write(f,dict(spec=design,epoch=epoch,model=net.state_dict()))
   ledger[str(epoch)]=dict(sha=sha(f),digest=digest(forecast),singleton=gap)
   say('SAVED',name,epoch,ledger[str(epoch)]['sha'],gap)
   del forecast
  if epoch%3==0:
   write(resume,dict(spec=design,model=net.state_dict(),optimizer=opt.state_dict(),schedule=sched.state_dict(),history=log,ledger=ledger))
 if mini:
  x,d=issue(net,z.probes)
  say('CHECKED',name,x.shape,d)
  return
 assert len(ledger)==4
 del net,opt,sched
 preds=replay(z,rel,arm,root,ledger,device)
 save(path/'forecast.npz',q=z.idx,t=axis(),scores=preds,support=z.support,
     columns=np.array(['exposure','retained','shared',*CODES,*['scale_'+v for v in CODES]]))
 meta=dict(spec=design,models=ledger,history=log,forecast_sha=digest(preds),prediction=sha(path/'forecast.npz'),
  device=torch.cuda.get_device_name(),outcomes_read=False,elapsed=round(time.time()-tic,3))
 note(marker,meta)
 # Replace only this run's rolling state with a completion pointer. All four model
 # files and training manifests are durable before dropping optimizer momentum.
 write(resume,dict(completed=sha(marker),models=ledger))
 say('VERIFIED',name,sha(marker),meta['elapsed'])
def run(args):
 assert len(args.arms.split(','))>0
 modes=args.arms.split(',')
 assert all(k in ARMS for k in modes)
 device='cpu'if args.smoke else 'cuda'
 if device=='cuda':
  assert torch.cuda.is_available()
  torch.set_float32_matmul_precision('highest')
  torch.cuda.set_per_process_memory_fraction(.60)
 torch.set_num_threads(int(os.environ.get('THREADS','3')));torch.set_num_interop_threads(1)
 for strict in (False,True):
  todo=[k for k in modes if (k=='strict')==strict]
  if not todo:continue
  z=history(dataset(strict),device,args.smoke)
  say('READY',device,todo,z.n,len(z.inputs),sum(int(v>0)for v in z.support))
  for name in todo:
   train(z,name,args.seed,args.smoke,device)
   gc.collect()
   if device=='cuda':torch.cuda.empty_cache()
  del z
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=731921);p.add_argument('--smoke',action='store_true')
 p.add_argument('--arms',default=','.join(ARMS));cfg=p.parse_args()
 with threadpool_limits(limits=3):run(cfg)
