"""Generate out-of-component nominations for 2024 and through-2024 nominations for 2025."""
from roster18 import *
import kernel18 as kernel
import torch
from threadpoolctl import threadpool_limits
REP=2048.
def decode(v,k):return v[k+'_id'],v[k+'_feature'].astype('f')/REP
def run(probe):
 assert LOCAL and SCOPE=='publication'and torch.cuda.is_available()
 expect('history')
 if not probe and mark('screen').exists():expect('screen');return
 torch.set_num_threads(2)
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.set_grad_enabled(False)
 dat=read(ROOT/'update.npz')
 x=read(ROOT/'queries.npz','row','packed','slate','fold','train_group')
 forecast={};controls=[];start=time.time()
 take=np.zeros(len(x['row']),'i1')
 for f in [0]if probe else [0,1,2,3,4,5,6,-1]:
  keep=np.where(x['fold']==f)[0]
  if probe:keep=keep[:18]
  q=x['packed'][keep];base=x['slate'][keep,0]
  v,b=kernel.apply(dat,q,base,f,size=156)
  if f>=0:assert not np.intersect1d(dat['block'][b.reference],x['train_group'][keep]).size
  assert np.array_equal(v['real'][0],v['exchange'][0])
  unchanged=[0,3,4,5,8,9,10]
  np.testing.assert_array_equal(v['real'][1][:,:,unchanged],v['exchange'][1][:,:,unchanged])
  sample=[4,1,4,0,6,7]
  cpu,_=kernel.apply(dat,q[sample],base[sample],f,1,'cpu')
  for k,(ids,z)in v.items():
   np.testing.assert_array_equal(ids[sample],cpu[k][0])
   worst=np.abs(z[sample]-cpu[k][1]).max()
   assert worst<.0003
   peak=int(round(float(np.max(z))*REP))
   assert peak<65536 and np.min(z)>=0
   if not probe:
    for suffix,a in [('id',ids),('feature',np.round(z*REP).astype('u2'))]:
     key=k+'_'+suffix
     if key not in forecast:forecast[key]=np.zeros((len(x['row']),*a.shape[1:]),dtype=a.dtype)
     forecast[key][keep]=a
   controls.append(dict(fold=f,mode=k,n=len(keep),sources=len(b.reference),shift=b.change,worst=float(worst),peak=peak))
  take[keep]+=1
  stamp('ranked',f,'sources',len(b.reference),'exchange',b.change,'scheduled',len(q),'elapsed',round(time.time()-start,2),torch.cuda.max_memory_allocated())
 if probe:return
 assert (take==1).all()
 p=ROOT/'neighbour.npz';compressed(p,**forecast)
 seal('screen',[p],earlier=sha(mark('history')),code=sha(Path(__file__)),method=sha(Path(kernel.__file__)),checks=controls,
    seconds=time.time()-start,columns=kernel.COLS,scale=REP,torch=torch.__version__,device=torch.cuda.get_device_name(0))
if __name__=='__main__':
 with threadpool_limits(limits=2):run('--probe'in sys.argv)
