"""Search the fixed public history, then expose only subject-local summaries.

An int32 table of set intersections with a float16 fallback. Every bit count is
an integer <= 2048. Ties in article scores are resolved by fixed document code.
"""
from register19 import *
import torch,argparse
from types import SimpleNamespace as NS
WEIGHTS=(.36,.18,.17,.15,.14)
NKEEP=128
STEP=72
ROWS=STEP*6
SCALE=16384
BANKHASH='a662839d20b323aa405fe3c35f1803d4b59077306190b40d1a9af499dc5ca9fe'
RANK=ASSETS/'neighbors';RECEIPTS=MEMO/'neighbors'
def config():
 return dict(graph=BANKHASH,source=sha(HERE/'nearest19.py'),basis=conf(),kernel=WEIGHTS,bank=FIELDS[FP],
     chunk=ROWS,docs=NKEEP,scale=SCALE,torch=str(torch.__version__))
def Tn(a,device):
 return torch.as_tensor(np.ascontiguousarray(a),device=device)
def column(a,device):return Tn(a.astype('i8'),device)
def mode(g,key,device):
 z=g[key];mol=g['local'];a=mol*0+g['identity'][mol]
 # One nearest match per primary fingerprint within each document.
 val=z.astype('i8')*len(g['ix'])+a
 unit,code=np.unique(val,return_inverse=True);code=code.ravel().astype('i8')
 doc=unit//len(g['ix'])
 point=z.astype('i8')*S+g['tag'];edges,idx=np.unique(point,return_inverse=True)
 row,count=np.unique(doc,return_counts=True)
 np.testing.assert_array_equal(row,np.arange(COUNT))
 assert 1<=count.min()and count.max()<5000
 assert len(edges)==56807
 segment=2*idx.ravel()+(1-g['sign'])
 assert len(segment)==len(mol) and segment.min()>=0
 return NS(unique=len(unit),multi=column(code,device),docs=column(doc,device),
     count=Tn(count.astype('f'),device),edge=column(segment,device),which=column(edges//S,device),
     elements=edges)
def prepare(g,device):
 info={k:mode(g,k,device)for k in ('doc','exchange')}
 np.testing.assert_array_equal(info['doc'].elements,info['exchange'].elements)
 index=g['tag'].astype('i8')*4+g['endpoint']*2+(1-g['sign'])
 return NS(groups=info,labels=column(index,device),address=column(g['local'],device))
def peak(x,ids,n):
 ans=x.new_zeros((len(x),n))
 return ans.scatter_reduce_(1,ids.expand(len(x),-1),x,'amax',include_self=True)
def totals(x,ids,n):
 # Fixed-point contributions give order-independent support counts.
 return torch.zeros((len(x),n),dtype=torch.int32,device=x.device).scatter_add_(
   1,ids.expand(len(x),-1),x.int())
def selected(x,g):
 n=len(x);a=peak(x,g.multi,g.unique)
 nearest=peak(a,g.docs,COUNT)
 same=nearest[:,g.docs]
 gap=(same-a).clamp_min_(0)
 eff=totals(torch.exp(-24.*gap).mul_(SCALE).round_(),g.docs,COUNT).float()/SCALE
 tight=totals(gap<=.04,g.docs,COUNT).float()
 mean=totals((a*SCALE).round_(),g.docs,COUNT).float()/SCALE/g.count
 second=peak(a.masked_fill(gap<=2.e-6,0.),g.docs,COUNT)
 ties=totals(gap<=2.e-6,g.docs,COUNT)
 # Two different training identities may be equally near.
 second=torch.where(ties>1,nearest,second)
 e=eff.clamp_min(1.)
 rank=nearest+.052*e.log()-.037*g.count.log()
 # Integer address as deterministic secondary key. No score is perturbed.
 code=(rank*1.e6).round().long()*COUNT-torch.arange(COUNT,device=x.device)
 rows=torch.topk(code,NKEEP,sorted=True).indices
 first=torch.arange(n,device=x.device)[:,None]
 stats=torch.stack([f[first,rows] for f in [nearest,second,mean,e,tight,rank]],dim=-1)
 assert stats.isfinite().all()
 # Signed nearest historical evidence in every selected article-target cell.
 lookup=torch.full((n,COUNT),-1,dtype=torch.int32,device=x.device)
 lookup[first,rows]=torch.arange(NKEEP,dtype=torch.int32,device=x.device)
 hit=lookup[:,g.which]>=0
 i,j=torch.where(hit)
 close=peak(x,g.edge,2*len(g.which)).view(n,-1,2)[i,j]
 card=hit.sum(1).cpu().numpy().astype('i4')
 assert card.min()>=NKEEP
 return dict(docs=rows.cpu().numpy().astype('i2'),stats=stats.half().cpu().numpy(),
   counts=card,targets=j.cpu().numpy().astype('u2'),proximity=close.half().cpu().numpy())
def report(t,m):
 event=t[:,m.address]
 direct=peak(event,m.labels,4*S)
 result={'direct':direct.view(len(t),S,4).half().cpu().numpy()}
 for k,g in m.groups.items():
  for key,v in selected(event,g).items():result[k+'_'+key]=v
 return result
def unpack(p):
 return np.unpackbits(p,axis=-1,bitorder='little').astype('i1',copy=False)
def initialize(g,device,fast=True):
 ix=g['ix'];n=len(ix);pad=(-n)%16
 packed=np.load(pin(FP,FIELDS[FP]),mmap_mode='r')
 table=[];freq=[]
 for j in range(5):
  x=torch.zeros((n+pad,2048),device=device,dtype=torch.int8)
  for start in range(0,n,8192):
   sl=slice(start,min(start+8192,n));x[sl]=Tn(unpack(packed[ix[sl],j]),device)
  table.append(x);freq.append(x.sum(1,dtype=torch.int32).float())
  if j==0:log('allocated',len(ix),pad)
 return NS(x=table,f=freq,n=n,fast=fast)
def similarity(a,p):
 n=len(p);pad=max(32,((n+15)//16)*16)-n
 data=np.pad(p,((0,pad),(0,0),(0,0)))if pad else p
 out=None
 for j in range(5):
  bank=a.x[j]
  raw=Tn(unpack(data[:,j]),bank.device)
  count=raw.sum(1,dtype=torch.int32).float()
  # Only the matmul with 0/1 inputs is reduced precision.
  if a.fast:part=torch._int_mm(raw,bank.T).float()
  else:
   part=torch.cat([raw.half().matmul(y.half().T).float()for y in bank.split(49152)],dim=1)
  total=(a.f[j][None,:]+count[:,None]-part).clamp_min_(1.)
  value=part.div_(total).mul_(WEIGHTS[j])
  if out is None:out=value
  else:out.add_(value)
 return out[:n,:a.n]
def exact(fp,addresses):
 bank=np.load(FP,mmap_mode='r')
 bits=unpack(bank[addresses]).astype('i4')
 shapes=[]
 for j in range(5):
  x=unpack(fp[:,j]).astype('i4');y=bits[:,j]
  xy=x@y.T
  shapes.append(WEIGHTS[j]*xy/(x.sum(1)[:,None]+y.sum(1)[None,:]-xy).clip(1))
 return sum(shapes)
def check(g,m,a,fp):
 test=fp[[0,1,2,400,14922,0,-1,8123]]
 a0=similarity(a,test)
 rng=np.random.default_rng(60271)
 ids=np.unique(np.r_[rng.choice(a.n,128,replace=False),torch.argmax(a0,1).cpu().numpy()])
 local=exact(test,g['ix'][ids])
 diff=float(abs(local-a0[:,column(ids,a0.device)].cpu().numpy()).max())
 assert diff<3.e-6,diff
 assert float(a0.min())>=0 and float(a0.max())<=1.00001
 a1=similarity(a,test[[0]])
 torch.testing.assert_close(a1,a0[:1],rtol=0.,atol=0.)
 b=report(a0,m);c=report(a1,m)
 for name,v in c.items():
  np.testing.assert_array_equal(v,b[name][:len(v)])
 for key in ['doc','exchange']:
  data=m.groups[key]
  z=g[key];x=a0[0].cpu().numpy()[g['local']]
  arch=np.zeros(COUNT,'f');np.maximum.at(arch,z,x)
  top=b[key+'_docs'][0];np.testing.assert_array_equal(arch[top].astype('f2'),b[key+'_stats'][0,:,0])
  rows=b[key+'_targets'][:int(b[key+'_counts'][0])].astype('i8')
  j=rows[[0,8,19,-1]];table=data.elements[j]
  for k,u in enumerate(table):
   mask=z.astype('i8')*S+g['tag']==u
   v=[x[mask&(g['sign']==w)].max(initial=0.)for w in [1,0]]
   np.testing.assert_array_equal(np.asarray(v,'f2'),b[key+'_proximity'][[0,8,19,len(rows)-1][k]])
 log('PASS',diff,len(ids),a.fast)
 return dict(difference=diff,columns=len(ids),method='int8' if a.fast else 'mixed16')
def load_queries(g):
 f=read(pin(WORK/'profiles/late_inputs.npz',HISTORY),'q','fp')
 np.testing.assert_array_equal(f['q'],g['query'])
 return f['fp']
def path(k):
 return RANK/f'part_{k:02d}.npz',RECEIPTS/f'part_{k:02d}.json'
def run(test,slow):
 device='cuda';assert torch.cuda.is_available()
 torch.cuda.set_per_process_memory_fraction(.68)
 torch.set_num_threads(int(os.getenv('THREADS','3')))
 torch.set_num_interop_threads(1)
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 g,h=graph();assert h==BANKHASH
 fp=load_queries(g)
 m=prepare(g,device)
 a=initialize(g,device,not slow);spec=config()
 if a.fast:
  try:similarity(a,fp[:8]);torch.cuda.synchronize()
  except RuntimeError as failed:
   log('FP16 matrix fallback',str(failed)[:170]);a.fast=False
 checks=check(g,m,a,fp)
 log('start',len(fp),torch.cuda.max_memory_allocated()//2**20)
 if test:return
 verified={}
 for low in range(0,len(fp),ROWS):
  k=low//ROWS;dest,ledger=path(k)
  high=min(low+ROWS,len(fp))
  if ledger.exists():
   h=json.loads(ledger.read_text());assert h['config']==spec and sha(dest)==h['file']
   verified[str(k)]=sha(ledger);continue
  tick=time.monotonic();part={}
  for start in range(low,high,STEP):
   z=similarity(a,fp[start:min(start+STEP,high)])
   r=report(z,m)
   for name,v in r.items():part.setdefault(name,[]).append(v)
   del z,r
  saved={name:np.concatenate(v)for name,v in part.items()}
  saved['q']=g['query'][low:high]
  assert saved['direct'].shape==(high-low,S,4)and np.isfinite(saved['direct']).all()
  for arm in ('doc','exchange'):
   assert saved[arm+'_counts'].sum()==len(saved[arm+'_targets'])==len(saved[arm+'_proximity'])
   assert np.isfinite(saved[arm+'_proximity']).all()
  put(dest,**saved)
  js(ledger,dict(config=spec,checks=checks,first=low,last=high,file=sha(dest),query=digest(saved['q']),
    seconds=round(time.monotonic()-tick,3),peak_mib=int(torch.cuda.max_memory_allocated()//2**20)))
  verified[str(k)]=sha(ledger)
  log('SHARD',k,high,round(time.monotonic()-tick,2),len(saved['doc_targets']),int(dest.stat().st_size//2**20),
    torch.cuda.max_memory_allocated()//2**20)
  del saved,part
 js(MEMO/'retrieval.json',dict(config=spec,documents=COUNT,proteins=S,rows=len(fp),parts=verified,checks=checks,flags='no-evaluation-labels'))
 log('CLOSED',sha(MEMO/'retrieval.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--slow',action='store_true');args=p.parse_args()
 with torch.no_grad():run(args.check,args.slow)
