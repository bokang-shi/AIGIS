"""Full-catalogue historical training and independent blind query scoring.

No development labels, queries in a loss, or validation-based stopping.
Prescribed snapshots are averaged in prediction space before inspection.
A CPU process can run all three treatments with sparse input updates instead.
"""
from bench import *
from motif_features18 import CACHE,MODEL,DIR,FIELDS,H,TOTAL,ROLE
from motif_dictionary18 import verified,NUM_FOLD
from motif_teacher18 import verified_labels
from series_paths18 import digest,compressed
import motif_model18 as m
import torch,math,gc
ORDERS=('active','reported','conditional','balanced','context','selective')
def fixed_scores(z):
 from scipy.special import log_expit
 a,b,s,g,r,p=np.moveaxis(z,-1,0)
 def centered(x):return x-x.max(1,keepdims=True)
 a=centered(a);b=centered(b);p=centered(p)
 c=a+log_expit(s)
 return (b,a,c,.57*b+.43*c,.52*b+.28*c+.20*p,.57*b+.43*c+.36*np.tanh(g)+.54*np.tanh(r))
def locations(name):
 assert name in m.CONFIGS
 return MODEL/name,CACHE/(name+'.npy'),DIR/(name+'_prior.npz'),REPORT/('motif_learn_'+name+'.json')
def materials(name,device):
 assert tuple(FIELDS)==m.TOKENS and NUM_FOLD==m.FOLDS
 vocab=[];sizes=[];proof=[];status=None;roster=None
 for j in range(len(FIELDS)):
  matrices,data,record,shards=verified(j)
  if roster is None:roster=shards
  else:assert roster==shards
  if status is None:status=matrices['status'].copy()
  else:np.testing.assert_array_equal(status,matrices['status'])
  fold=data['folded']if name=='folded'else None
  sizes.append(NUM_FOLD if fold is not None else len(data['value']))
  vocab.append(m.SparseBags(matrices,device,fold))
  proof.append(record)
  log('registered motifs',name,FIELDS[j],sizes[-1],int(matrices['ptr'][-1]))
  del matrices,data,fold;gc.collect()
 teacher,pin=verified_labels()
 eligible=np.flatnonzero((np.diff(teacher['ptr'])>0)&(status[:H]>0))
 assert len(eligible)>1080000 and eligible.max()<H
 assert np.all(status[H:]>0)and len(status)==TOTAL
 prior=m.biases(teacher)
 labels=m.Labels(teacher,device)
 receptor=teacher['receptor']
 del teacher;gc.collect()
 return vocab,labels,sizes,prior,eligible,receptor,dict(labels=pin,dictionaries=proof,shards=roster)
def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def save(path,payload):
 atomic(path,lambda f:torch.save(payload,f))
 return sha(path)
def restore(path,pin,device):
 assert sha(path)==pin
 return torch.load(path,map_location=device,weights_only=True)
def run_epochs(name,net,banks,labels,eligible,device,dest,cfg,epochs,batch,saves):
 t=time.time();key=signature(cfg)
 optim=m.optimizer(net,cfg['sparse_updates'])
 cursor=dest/'current.json';state=dest/'recovery.pt'
 start=0;cards={};trace=[]
 if cursor.exists():
  entry=json.loads(cursor.read_text())
  assert entry['key']==key
  if state.exists()and entry['digest']==sha(state):
   z=restore(state,entry['digest'],device)
   assert z['key']==key and z['epoch']==entry['epoch']
   net.load_state_dict(z['model'])
   for op,saved in zip(optim,z['optimizer'],strict=True):op.load_state_dict(saved)
   start=z['epoch'];cards=z['cards'];trace=z['trace'];del z;gc.collect()
   for f,h in cards.items():assert sha(dest/f)==h
   log('resumed complete historical epoch',name,start)
 batches=math.ceil(len(eligible)/batch)
 for ep in range(start,epochs):
  tick=time.time()
  seed=cfg['seed']+ep*1829
  torch.manual_seed(seed)
  schedule=np.random.default_rng(seed).permutation(eligible)
  net.train()
  stat=torch.zeros(len(m.HEADS)+1,device=device,dtype=torch.float64)
  for j in range(batches):
   ids=schedule[j*batch:(j+1)*batch]
   progress=(ep*batches+j)/(epochs*batches)
   step=m.step(net,banks,labels,ids,optim,name=='context',progress,cfg['amp'])
   stat+=step.double()*len(ids)
   if j in (0,48) and ep==start:
    loss=step.cpu().numpy().tolist()
    log('initial objective',name,j+1,batches,loss,round(time.time()-tick,2))
    assert np.isfinite(loss).all()
  entry=(stat/len(eligible)).cpu().numpy()
  assert np.isfinite(entry).all()
  trace.append(dict(epoch=ep+1,seconds=time.time()-tick,objective=entry.tolist(),rows=len(schedule),
     roster=digest(schedule.astype('i4'))))
  log('historical epoch',name,ep+1,epochs,np.round(entry,5).tolist(),round(time.time()-tick,2))
  if ep+1 in saves:
   f=dest/f'epoch_{ep+1:02d}.pt'
   cards[f.name]=save(f,dict(key=key,epoch=ep+1,model=net.state_dict()))
  if (ep+1)%4==0 or ep+1==epochs:
   check=save(state,dict(key=key,epoch=ep+1,model=net.state_dict(),optimizer=[op.state_dict()for op in optim],cards=cards,trace=trace))
   jwrite(cursor,dict(key=key,epoch=ep+1,digest=check,checkpoints=cards,trace=trace))
 assert len(cards)==len(saves)and len(trace)==epochs
 return cards,trace,time.time()-t
@torch.inference_mode()
def evaluate(net,banks,ids,weights,device,key):
 output=None
 net.eval()
 def score(rows):
  v=net([x.rows(rows)for x in banks])
  return v.detach().cpu().numpy().transpose(0,2,1)
 sample=np.array([2,len(ids)-1,0,2,8,3],dtype='i4')
 checks={}
 for f,h in weights:
  model=restore(f,h,device)
  assert model['key']==key
  net.load_state_dict(model['model'])
  del model;gc.collect()
  if output is None:output=np.zeros((len(ids),net.k,len(m.HEADS)),'f')
  cmp=score(ids[sample]);single=score(ids[sample[:1]])
  check=np.zeros_like(cmp)
  for i in range(0,len(ids),512):
   j=min(len(ids),i+512)
   y=score(ids[i:j]);output[i:j]+=y/len(weights)
   keep=(sample>=i)&(sample<j)
   check[keep]=y[sample[keep]-i]
  # Small batch GEMM accumulation patterns differ on some GPUs.
  err=np.max(abs(cmp-check));one=np.max(abs(single-check[:1]))
  assert np.isfinite(output).all()and max(err,one)<.001,(err,one)
  checks[f.name]=dict(batch_delta=float(err),single_delta=float(one))
 return output,checks
def rank_all(z,receptor,depth=24):
 top=np.empty((len(z),len(ORDERS),depth),'i2')
 precision={}
 for i in range(0,len(z),256):
  x=z[i:i+256].astype('f')
  for h,score in enumerate(fixed_scores(x)):
   top[i:i+len(x),h]=receptor[np.argsort(-score,axis=1,kind='stable')[:,:depth]]
 return top
def main(slot,cpu=False):
 assert ON_CX3 and 0<=slot<len(m.CONFIGS)
 t=time.time()
 name=m.CONFIGS[slot];dest,matrix,packet,proof=locations(name)
 device=torch.device('cpu'if cpu else'cuda')
 torch.set_num_threads(THREADS)
 if not cpu:
  assert torch.cuda.is_available()
  # FP32 inference makes singleton and reversed-batch checks interpretable.
  torch.backends.cuda.matmul.allow_tf32=False
 banks,labels,sizes,prior,eligible,receptor,receipts=materials(name,device)
 config=dict(code=sha(Path(__file__)),model=sha(Path(m.__file__)),role=ROLE,source=receipts,name=name,seed=m.SEED,
  vocabulary=sizes,rows=len(eligible),learner_roster=digest(eligible.astype('i4')),orders=ORDERS,heads=m.HEADS,
  epochs=m.EPOCHS,saves=m.SAVES,batch=m.BATCH,assessed_labels=0,sparse_updates=cpu,
  amp=not cpu and torch.cuda.is_bf16_supported(),torch=str(torch.__version__),receptors=digest(receptor),test_rows=N)
 key=signature(config)
 dest=dest/key[:20];dest.mkdir(parents=True,exist_ok=True)
 net=m.Predictor(sizes,prior,m.SEED,cpu_sparse=cpu).to(device)
 log('fitting fixed objective',name,device,len(eligible),sizes,config['amp'],round(time.time()-t,2))
 cards,trace,fit_seconds=run_epochs(name,net,banks,labels,eligible,device,dest,config,m.EPOCHS,m.BATCH,m.SAVES)
 expected=[f'epoch_{ep:02d}.pt'for ep in m.SAVES]
 assert set(cards)==set(expected)
 del labels;gc.collect()
 if not cpu:torch.cuda.empty_cache()
 z,parity=evaluate(net,banks,np.arange(H,TOTAL),[(dest/f,cards[f])for f in expected],device,key)
 assert z.shape==(N,len(receptor),len(m.HEADS)) and len(receptor)==2117
 atomic(matrix,lambda f:np.save(f,z,allow_pickle=False))
 top=rank_all(z,receptor)
 assert np.isfinite(z).all()
 compressed(packet,receptor=receptor,top=top,biases=prior,views=np.array(ORDERS),heads=np.array(m.HEADS))
 done(proof.stem,[packet],signature=key,configuration=config,performance=trace,weights=cards,parity=parity,
      matrix=sha(matrix),gpu_peak=0 if cpu else torch.cuda.max_memory_allocated(),fit_seconds=fit_seconds,seconds=time.time()-t)
 log('registered blind predictions',name,top.shape,round(time.time()-t,2))
def fixture():
 assert not ON_CX3
 m.fixture()
 import tempfile
 # End-to-end synthetic test including actual checkpoint resume and inference.
 n=167;k=37
 rng=np.random.default_rng(69304)
 dev=torch.device('cpu');torch.set_num_threads(1)
 lengths=rng.integers(1,8,n,dtype='i4')
 ptr=np.r_[0,lengths.cumsum()].astype('i4')
 y=rng.uniform(0,1,(ptr[-1],8)).astype('f');y[:,2]=y[:,2]>.65
 data=dict(ptr=ptr,index=rng.integers(0,k,len(y),dtype='i4'),value=y,peer_ptr=ptr,peer_index=rng.integers(0,k,len(y),dtype='i4'),
           peer_weight=y[:,3].copy(),receptor=np.arange(k))
 bank=m.SparseBags(dict(ptr=ptr,index=data['index'],weight=y[:,0].copy()),dev)
 bags=[bank]*4;labels=m.Labels(data,dev);prior=m.biases(data)
 valid=np.arange(128)
 cfg=dict(sparse_updates=True,amp=False,seed=m.SEED);name='context'
 DIR.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=DIR)as tmp:
  p=Path(tmp)
  net=m.Predictor([k]*4,prior,cpu_sparse=True)
  args=(name,net,bags,labels,valid,dev,p,cfg,3,32,(2,3))
  cards,trace,_=run_epochs(*args)
  cards2,trace2,_=run_epochs(*args)
  assert cards==cards2 and trace==trace2
  z,parity=evaluate(net,bags,np.arange(len(valid),n),[(p/f,h)for f,h in cards.items()],dev,signature(cfg))
  order=rank_all(z,np.arange(k))
  np.testing.assert_array_equal(rank_all(z[::-1],np.arange(k))[::-1],order)
  assert order.shape==(n-len(valid),len(ORDERS),24)
  print('verified all prescribed epochs, resume, score order and singleton invariance',parity)
if __name__=='__main__':fixture()if '--fixture'in sys.argv else main(SLOT-1,'--cpu'in sys.argv)
