"""Score all directly measured proteins, then join unsigned nomination banks. No test outcomes."""
from paths18 import *
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'arena'))
import compete18 as base
import bank18
from prepare18 import settings,inputs,NS,assemble,threadpool_limits,torch,gc
from scipy import sparse
HOME=R/'relation'
MARK='relation_'
REG=A/'full'
PINS={
 'registry/union_place/inputs.npz':'395386ba0fc91c21475ccdd7381db8bb2e8c032c355fc9aa8d713b89b569babd',
 'registry/forward_union/chronology.npz':'771d32658ac96b7659784dd7c0e2400cf9f8160b360d2ddf5787a8047c603271',
 'registry/full/esm.npy':'47db9ba7b56444138754f18e8b6c28e0da475e8bd240b04778aaf0a15bb4211d',
 'registry/full/pfam.npz':'b3c025754305ccf6571207cdbce80da0acf2eeebd5cb2b7142f5e146606e47bd',
 'registry/full/axis.npz':'e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad'}
KNOWN=('strict','specific','sparing')
COLD=('queue','early','original','solo','standard','projection','shared','shared_static','time_conditional','time_interaction','biology','closed_shared')
COLUMNS=28+15+len(KNOWN+COLD)+2
BASE=72
def tensor(x,dtype=torch.long):return torch.as_tensor(x,dtype=dtype,device='cuda')
def previous(a):
 for name,h in PINS.items():assert sha(R/name)==h,name
 h=read(A/'union_place/inputs.npz','arm','origin','confidence','specific_confidence',*KNOWN,*COLD)
 c=read(A/'forward_union/chronology.npz','arm','origin','train','test')
 for k in ('origin','arm'):assert np.array_equal(h[k],c[k])
 r=a.data['row'];assert np.array_equal(r,np.r_[np.flatnonzero(c['train']),np.flatnonzero(c['test'])])
 for name in KNOWN+COLD:
  z=h[name];assert z.min()>=0 and z.max()<20429 and (a.recent['known'][z]==(name in KNOWN)).all()
  assert (np.diff(np.sort(z,1),axis=1)>0).all()
 return {k:tensor(h[k][r],torch.float32 if 'confidence'in k else torch.long) for k in (*KNOWN,*COLD,'confidence','specific_confidence')}
def individual(a,b):
 # Resolve the best positive, weak and untyped match under each of the five views.
 dev='cuda';ti=time.time()
 lut=tensor(np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1),torch.float16)
 fp=tensor(a.data['packed'],torch.uint8)
 q=torch.empty((5,len(fp),2048),device=dev,dtype=torch.float16)
 for i in range(0,b.n,1024):q[:,i:i+1024]=bank18.bits(fp[i:i+1024],lut)
 totals=q.sum(2,dtype=torch.float32)[:,:,None]
 off=a.older['earlier_offset'];loc=a.older['earlier_rows']
 memory=tensor(np.ascontiguousarray(a.raw[loc]),torch.uint8);sign=tensor(a.sign,torch.int8)
 # Quantise only the new bounded single-view channel. Exact FP32 features stay in the parent model.
 out=torch.zeros((b.n,b.earlier,15),device=dev,dtype=torch.uint8)
 for step,j in enumerate(np.argsort(-np.diff(off)[b.base[:b.earlier]])):
  t=b.base[j];beg,end=off[t:t+2];v=bank18.bits(memory[beg:end],lut);s=sign[beg:end]
  w=v.sum(2,dtype=torch.float32)[:,None,:];chunk=min(8192,max(96,2400000//(end-beg)))
  for i in range(0,b.n,chunk):
   sl=slice(i,min(i+chunk,b.n))
   overlap=torch.bmm(q[:,sl],v.transpose(1,2)).float()
   sim=overlap/(w+totals[:,sl]-overlap).clamp_min(1.)
   raw=torch.cat([sim.amax(2),(sim*(s==1)).amax(2),(sim*(s<0)).amax(2)],0).T
   out[sl,j]=(raw*255).round().clamp(0,255).byte()
  if step in (0,19,149,599,1100,b.earlier-1):stamp('views',step+1,round(time.time()-ti,1))
 out[tensor(a.veto,torch.bool)]=0
 return out
def merge(a,b,individual,prior):
 # Retain every compulsory historical and refreshed nomination. Fill the
 # available direct budget with high chemical matches across views.
 known=tensor(a.recent['known'],torch.bool)
 origin=tensor(b.seen);addr=tensor(b.base);fresh=addr[b.earlier:]
 extra=[prior[k]for k in COLD]
 width=BASE+18+144
 n=b.n;shape=(n,width)
 raw=torch.zeros((*shape,COLUMNS),device='cuda',dtype=torch.float16)
 ids=torch.full(shape,-1,device='cuda',dtype=torch.int32)
 for q in torch.arange(n,device='cuda').split(256):
  sz=len(q)
  ca=b.ids[q];short=ca.gather(1,b.small[q]).long()
  direct=b.raw[q,:b.earlier].float()
  view=individual[q].float()/255.
  rank=direct[:,:,23:].amax(2)
  chem=direct[:,:,4];fave=direct[:,:,9];new=direct[:,:,12]
  # Query-only view scaling cannot depend on the test library.
  peak=view[:,:,:5];limit=peak.amax(1,keepdim=True)
  ratio=(peak/limit.clamp_min(.1)).amax(2)
  pressure=.55*torch.maximum(chem,new)+.15*fave+.12*ratio+.18*rank
  forced=torch.cat([prior[k][q] for k in KNOWN],1)
  pressure.scatter_(1,origin[forced],2.)
  pressure.masked_fill_(rank>0,3.)
  # The first 18 keep their exact order; do not use scarce other direct slots on them.
  inside=torch.zeros_like(rank).bool()
  source=b.small[q]
  row,col=torch.where(source<b.earlier)
  inside[row,source[row,col]]=True
  pressure.masked_fill_(inside,-10.)
  i0=pressure.argsort(dim=1,descending=True,stable=True)[:,:BASE]
  v0=ca[:,b.earlier:].long().masked_fill(~b.valid[q,b.earlier:],-1)
  cold=torch.cat([v0,*[h[q]for h in extra]],1)
  allkeys=torch.cat([short,addr[i0],cold],1)
  pos=torch.full((sz,20430),10000,dtype=torch.long,device='cuda')
  rng=torch.arange(allkeys.shape[1],device='cuda')[None,:].expand_as(allkeys)
  pos.scatter_reduce_(1,allkeys+1,rng,'amin')
  ok=(allkeys>=0)&(pos.gather(1,allkeys+1)==rng)
  count=ok.sum(1)
  assert int(count.max())<=width
  row,col=ok.nonzero(as_tuple=True)
  step=(ok.long().cumsum(1)-1)[row,col]
  target=allkeys[row,col];ids[q[row],step]=target.int()
  pos.fill_(-1);pos[row,target+1]=step
  # Read the compact bank, including newly eligible receptor addresses.
  existing=b.ids[q].long();hit=pos.gather(1,existing+1)
  rr,cc=torch.where((hit>=0)&b.valid[q])
  x=q[rr];dst=hit[rr,cc]
  raw[x,dst,:28]=b.raw[x,cc]
  good=cc<b.earlier
  raw[x[good],dst[good],28:43]=individual[x[good],cc[good]].half()/255.
  assert torch.all(hit.gather(1,b.small[q])==torch.arange(18,device='cuda')[None,:])
  assert torch.all((hit>=0)|~b.raw[q,:,23:].any(2))
  for k,name in enumerate(KNOWN+COLD):
   indices=pos.gather(1,prior[name][q]+1);assert (indices>=0).all()
   values=(2./(torch.arange(indices.shape[1],device='cuda')+2)).half()
   raw[q[:,None],indices,43+k]=values[None]
  raw[q,:,-2]=prior['confidence'][q,None].half();raw[q,:,-1]=prior['specific_confidence'][q,None].half()
  assert torch.isfinite(raw[q]).all()
 lens=(ids>=0).sum(1);w=int(lens.max())
 stamp('width',w,round(float(lens.float().mean()),2),'usage',round(torch.cuda.max_memory_allocated()/2**30,3))
 return NS(raw=raw[:,:w],ids=ids[:,:w],known=known[ids[:,:w].clamp_min(0).long()],valid=ids[:,:w]>=0,
           width=w,n=n,rows=torch.arange(n,device='cuda'))
def study_data():
 settings();a=inputs();h=previous(a)
 b,record=assemble(a)
 assert verified('arena_bank')['pins']==base.signatures(a)
 more=individual(a,b)
 pool=merge(a,b,more,h)
 del h,b,more
 gc.collect();torch.cuda.empty_cache()
 pin={**PINS,**base.signatures(a),**{'candidate':sha(Path(__file__)),'new_plan':sha(HERE/'PLAN.md')}}
 return a,pool,pin
def addresses(a,pool):
 pair=tensor(a.data['fit_row']);t=tensor(a.data['fit_t']);y=tensor(a.data['fit_y'])*2-1
 assert int(pair.max())<a.n and len(pair)==27446
 truth=torch.zeros((a.n,pool.width),device='cuda',dtype=torch.int8)
 eq=pool.ids[pair]==t[:,None]
 assert int(eq.sum(1).max())<=1
 i,j=torch.where(eq);truth[pair[i],j]=y[i].to(torch.int8)
 direct=pool.known[:a.n];eligible=~tensor(a.veto[:a.n],torch.bool)
 train=torch.where(eligible)[0];assert len(train)==22289
 g=np.unique(a.data['train_group'],return_inverse=True)[1].ravel()
 w=tensor(np.maximum(1.,np.bincount(g)[g]/100.)**(-.38),torch.float32)
 coverage={k:{name:int(((truth==z)&flag&eligible[:,None]).sum())for name,flag in [('direct',direct),('transfer',~direct),('first18',(torch.arange(pool.width,device='cuda')<18)[None])]}for k,z in [('active',1),('weak',-1)]}
 stamp('training coverage',coverage)
 return NS(truth=truth,train=train,weight=w,coverage=coverage)
if __name__=='__main__':
 with threadpool_limits(2):
  a,b,pins=study_data();addresses(a,b)
  stamp('finished',b.raw.shape,torch.cuda.memory_allocated()/2**20)
