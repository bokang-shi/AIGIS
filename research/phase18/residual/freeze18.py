"""Export response coefficients for every measured protein, including unselected candidates."""
from curves18 import *
import sign18
ROOT=OUT
PLAN2=sha(HERE/'PAIRING.md')
def fit(fp,records,slot):
 d='cuda';lookup=torch.as_tensor(np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1),device=d,dtype=torch.float16)
 packed=torch.as_tensor(np.array(fp),device=d)
 catalog=targets(records[0])
 t,j,doc,y=records
 offsets=np.zeros(N+1,'i4');props=np.zeros((N,4),'f2');models=[];locations=[]
 residual=0.;total=0
 for key in sorted(catalog,key=int):
  rows=catalog[key]
  ix,v,penalty,vals,_,_=score_sign(j[rows],doc[rows],y[rows],336917+int(key)*101+slot)
  bits=lookup[packed[torch.as_tensor(ix,dtype=torch.long,device=d)].long()].reshape(len(ix),5,2048).transpose(0,1).contiguous()
  k=torch.empty((len(ix),len(ix)),device=d)
  for i in range(0,len(ix),640):
   sl=slice(i,i+640);k[sl]=polynomial(project(bits[:,sl],bits))
  k.diagonal().add_(torch.as_tensor(penalty,device=d,dtype=torch.float32))
  rhs=torch.as_tensor(v,device=d,dtype=torch.float32)
  alpha=torch.cholesky_solve(rhs,torch.linalg.cholesky(k))
  residual=max(residual,(k@alpha-rhs).abs().max().item())
  assert residual<.0035
  models.append(alpha[:,:3].cpu().numpy());locations.append(ix.astype('i4'))
  props[key]=vals;offsets[int(key)+1]=len(ix);total+=len(ix)
  del k,bits,rhs,alpha
  if len(models)%600==0:stamp('frozen',slot,len(models),total)
 stamp(slot,len(catalog),total,residual)
 return dict(offset=offsets.cumsum(dtype='i4'),values=props,coef=np.vstack(models),rows=np.concatenate(locations))
def export():
 assert SCOPE=='publication'and LOCAL and __debug__
 tag='residual_frozen'
 if (J/(tag+'.json')).exists():
  assert verified(tag)['code']==sha(Path(__file__));return
 assert verified('residual_decisions')['plan']==PLAN2
 for k in ('early','recent'):
  assert verified('residual_measure_'+k)['code']==sha(HERE/'curves18.py')
 for k in ('early','full'):
  assert verified('residual_trees_'+k)['features']==sha(Path(sign18.__file__))
 torch.set_num_threads(2);torch.set_grad_enabled(False)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.cuda.set_per_process_memory_fraction(.56)
 _,e=history();p=D/'prints.npy';assert sha(p)==lb.FIVE
 initial=fit(np.load(p,mmap_mode='r'),(e['t'],e['lig'],e['doc'],e['active'].astype('f')*2-1),-2)
 early=np.unique(e['lig'])
 old.expect('history');r=read(old.ROOT/'update.npz')
 m=r['labels']!=0
 recent=fit(r['packed'],tuple(r[k][m]for k in ('targets','reference','study','labels')),-1)
 assert np.array_equal(r['known'],np.diff(initial['offset'])>0)
 assets={**{'earlier_'+k:v for k,v in initial.items()},**{'recent_'+k:v for k,v in recent.items()}}
 d=ROOT/'course.npz';pack(d,earlier_all=early,**assets)
 done(tag,[d],source=sha(HERE/'curves18.py'),code=sha(Path(__file__)),basis=lb.FIVE,atoms=len(early),
     historical=int(np.sum(np.diff(initial['offset'])>0)),recent=int(np.sum(np.diff(recent['offset'])>0)),
     forecasts=sha(J/'residual_decisions.json'),refresh=sha(old.mark('pack')))
if __name__=='__main__':
 with threadpool_limits(2):export()
