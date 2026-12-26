"""Train graph, true ensemble and separation-matched permutation treatments.

Each trained predictor receives identical, order-sealed identity batches.
Training-only checkpoints are resumable without rerunning data preparation.
Scoring exposes the 17,651 geometrically valid queries, without consulting
their later labels. Excluded chemistry will retain the upstream prediction.
"""
from stereo_pack18 import *
import stereo_net18 as model
import stereo_truth18 as study
import torch,gc
TASKS=model.TASKS
TRIALS=('reported','active','conditional','balanced','context','selective')
CODE=('stereo_pack18','stereo_truth18','stereo_net18','stereo_train18','motif_model18','motif_teacher18')
def paths(name):
 return STORE/name,TEMPORARY/(name+'.npy'),DEST/(name+'.npz'),REPORT/('stereo_train_'+name+'.json')
def fields(device,name):
 y,parent=study.verify();sources=[parent]
 rows=y['valid'];total=len(rows)
 bank=dict(node=np.zeros((total,LIMIT,len(ATOM)),'u1'),bond=np.zeros((total,WIDTH),'u1'))
 if name!='graph':bank['distance'if name=='geometry'else'permuted']=np.zeros((total,WIDTH),'u1')
 seen=np.zeros(total,'i1');stats=[]
 for slot in range(PARTS):
  z,pin=packed(slot);sources.append(pin)
  ids=np.searchsorted(rows,z['address'])
  np.testing.assert_array_equal(rows[ids],z['address'])
  np.testing.assert_array_equal(y['atoms'][ids],z['atoms'])
  assert not seen[ids].any()and len(np.unique(ids))==len(ids)
  seen[ids]+=1
  for k in bank:bank[k][ids]=z[k]
  del z;gc.collect()
  if slot%3==2:log('loaded registered inputs',slot+1,total)
 assert np.all(seen==1)and np.all(rows[:NVALID]<H)and np.all(rows[NVALID:]>=H)
 bank.update({k:y[k]for k in ('atoms','aliases','order')})
 frame=model.Frame(bank,name,device);del bank;gc.collect()
 labels=model.target.Labels(y,device);prior=model.target.biases(y)
 assert prior.shape==(len(TASKS),2117)and len(frame.alias)==440336
 return frame,labels,prior,y['receptor'],rows[NVALID:]-H,sources
def save(path,payload):
 atomic(path,lambda f:torch.save(payload,f))
 return sha(path)
def resume(path,pin,device):
 assert sha(path)==pin
 return torch.load(path,map_location=device,weights_only=True)
def train(net,frame,labels,folder,cfg,device):
 started=time.time();code=signature(cfg);opt=model.optimizer(net)
 trace=[];mark=folder/'check.json';state=folder/'resume.pt';checkpoints={}
 if mark.exists()and state.exists():
  saved=json.loads(mark.read_text());assert saved['code']==code
  if saved['digest']==sha(state):
   d=resume(state,saved['digest'],device);assert d['code']==code
   net.load_state_dict(d['weights']);opt.load_state_dict(d['learner'])
   trace=d['trace'];checkpoints=d['snapshots']
   assert len(trace)==saved['epoch']
   for v,h in checkpoints.items():assert sha(folder/v)==h
   log('resuming verified graph epoch',len(trace))
   del d;gc.collect()
 for ep in range(len(trace),cfg['epochs']):
  now=time.time()
  torch.manual_seed(cfg['seed']+ep*1981)
  schedule=frame.schedule(ep);net.train()
  total=len(frame.alias)-1;counter=0
  m=torch.zeros(len(TASKS)+2,device=device,dtype=torch.float64)
  arm=cfg['name']
  for j,part in enumerate(schedule):
   progress=(ep+counter/total)/cfg['epochs']
   stat=model.step(net,frame,labels,part,opt,progress,cfg['amp'])
   m+=stat.double()*len(part[0]);counter+=len(part[0])
   if j in (0,36)and ep==0:
    values=stat.cpu().tolist();log('first historical gradient',arm,j,values,round(time.time()-now,2))
    assert np.isfinite(values).all()
  assert counter==total
  details=(m/total).cpu().tolist();assert np.isfinite(details).all()
  indices=np.concatenate([np.column_stack((p[0],p[1]))for p in schedule]).astype('i4')
  row=dict(epoch=ep+1,examples=counter,batches=len(schedule),identity_schedule=digest(indices),
      objectives=details,elapsed=time.time()-now)
  trace.append(row);log('graph epoch',arm,ep+1,len(schedule),np.round(details,5).tolist(),round(row['elapsed'],2))
  if ep+1 in cfg['saves']:
   f=folder/f'epoch_{ep+1:02d}.pt'
   checkpoints[f.name]=save(f,dict(weights=net.state_dict(),code=code,epoch=ep+1))
  if (ep+1)%2==0 or ep+1==cfg['epochs']:
   stamp=save(state,dict(weights=net.state_dict(),code=code,learner=opt.state_dict(),trace=trace,snapshots=checkpoints))
   jwrite(mark,dict(code=code,digest=stamp,epoch=len(trace),trace=trace,snapshots=checkpoints))
 assert len(trace)==cfg['epochs']and len(checkpoints)==len(cfg['saves'])
 return checkpoints,trace,time.time()-started
@torch.inference_mode()
def classify(net,frame,ids,folder,checkpoints,device,code):
 sizes=frame.n[ids];bucket=np.searchsorted(model.BUCKETS,sizes)
 logits=np.zeros((len(ids),net.k,len(TASKS)),'f');parity=[]
 net.eval()
 def score(rows,length):
  out=net(*frame.rows(rows,length))
  return out.detach().cpu().numpy().transpose(0,2,1)
 # Verification deliberately includes different numbers of atoms and
 # padding within one batch. No graph influences another.
 perm=np.array([0,2,len(ids)-1,len(ids)//2,2])
 for name,h in sorted(checkpoints.items()):
  d=resume(folder/name,h,device);assert d['code']==code
  net.load_state_dict(d['weights']);del d
  offset=score(ids[perm],68)
  one=score(ids[perm[:1]],68)
  values=np.zeros_like(offset);count=np.zeros(len(ids),'i1')
  for b,length in enumerate(model.BUCKETS):
   keys=np.flatnonzero(bucket==b)
   for start in range(0,len(keys),192):
    index=keys[start:start+192];q=ids[index]
    batch=score(q,length);logits[index]+=batch/len(checkpoints)
    count[index]+=1
    match=np.isin(perm,index);values[match]=batch[np.searchsorted(index,perm[match])]
  assert np.all(count==1)and np.isfinite(logits).all()
  single=float(np.abs(one-values[:1]).max());delta=float(np.abs(values-offset).max())
  order=model.check_node_order(net,frame,ids[perm],68)
  assert max(single,delta,order)<.0004,(single,delta,order)
  parity.append(dict(file=name,single=single,batched=delta,atom_order=order))
 return logits,parity
def values(z):
 report,active,sign,grade,relative,peer=np.moveaxis(z,-1,0)
 def centered(x):return x-x.max(1,keepdims=True)
 a=centered(report);b=centered(active);p=centered(peer);c=a+log_expit(sign)
 return (a,b,c,.57*b+.43*c,.52*b+.28*c+.20*p,.57*b+.43*c+.36*np.tanh(grade)+.54*np.tanh(relative))
def rankings(z,axis,k=24):
 out=np.empty((len(z),len(TRIALS),k),'i2')
 for first in range(0,len(z),256):
  sl=slice(first,first+256)
  for j,v in enumerate(values(z[sl])):out[sl,j]=axis[np.argsort(-v,axis=1,kind='stable')[:,:k]]
 return out
def training(slot,cpu):
 assert ON_CX3 and slot in range(len(TREATMENTS))
 name=TREATMENTS[slot];device=torch.device('cpu'if cpu else'cuda')
 torch.set_num_threads(THREADS);torch.backends.cuda.matmul.allow_tf32=False
 start=time.time();log('starting chemical graphs',name,device)
 folder,matrix,path,receipt=paths(name)
 frame,labels,prior,axis,queries,sources=fields(device,name)
 cfg=dict(code={f:sha(HERE/(f+'.py'))for f in CODE},sources=sources,name=name,scope='original_only',
       epochs=model.EPOCHS,saves=model.SAVE,seed=model.SEED,buckets=model.BUCKETS,batch_sizes=model.SIZES,
       heads=TASKS,ranking=TRIALS,receptor=digest(axis),targets=len(axis),query=digest(queries),n=len(queries),
       labels_used=0,historical_aliases=len(frame.alias)-1,torch=str(torch.__version__),
       amp=not cpu and torch.cuda.is_bf16_supported(),device=str(device),node_width=model.WIDTH,layers=model.LAYERS)
 key=signature(cfg)
 folder=folder/key[:16];folder.mkdir(exist_ok=True,parents=True)
 net=model.Field(prior).to(device)
 log('training registered graph',name,cfg['historical_aliases'],sum(p.numel()for p in net.parameters()))
 checkpoints,trace,elapsed=train(net,frame,labels,folder,cfg,device)
 queries0=np.arange(NVALID,NVALID+NQUERY,dtype='i4')
 z,parity=classify(net,frame,queries0,folder,checkpoints,device,key)
 assert z.shape==(NQUERY,len(axis),len(TASKS))and np.isfinite(z).all()
 atomic(matrix,lambda file:np.save(file,z,allow_pickle=False))
 top=rankings(z,axis)
 compressed(path,query=queries,axis=axis,top=top,prior=prior,methods=np.asarray(TRIALS))
 done(receipt.stem,[path],configuration=cfg,signature=key,trace=trace,parity=parity,snapshots=checkpoints,
    training_seconds=elapsed,seconds=time.time()-start,matrix=sha(matrix),parameters=sum(p.numel()for p in net.parameters()),
    peak_bytes=0 if cpu else torch.cuda.max_memory_allocated())
 log('sealed label-blind receptor scores',name,top.shape,parity,round(time.time()-start,2))
def fixture():
 assert not ON_CX3
 device=torch.device('cpu');torch.set_num_threads(1)
 raw,labels,prior=model.synthetic(13,28,device)
 table=model.Frame(raw,'geometry',device)
 cfg=dict(name='geometry',amp=False,epochs=2,saves=[1,2],seed=model.SEED)
 folder=TEMPORARY/'graph_test'/str(os.getpid())
 folder.mkdir(exist_ok=True,parents=True)
 net=model.Field(prior);cards,trace,_=train(net,table,labels,folder,cfg,device)
 z,par=classify(net,table,np.arange(10),folder,cards,device,signature(cfg))
 assert rankings(z,np.arange(net.k)).shape==(10,6,24)
 other=model.Field(prior);restored,trace0,_=train(other,table,labels,folder,cfg,device)
 out,_=classify(other,table,np.arange(10),folder,restored,device,signature(cfg))
 assert trace==trace0 and cards==restored
 np.testing.assert_array_equal(z,out)
 print('resumed objective, rankings, singleton and ordering parity',par)
if __name__=='__main__':fixture()if '--fixture'in sys.argv else training(SLOT-1,'--cpu'in sys.argv)
