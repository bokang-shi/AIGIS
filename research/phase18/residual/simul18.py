"""Same-kernel simultaneous study sign reassignments and exact conditional expectation."""
from curves18 import *
import curves18 as core
from types import FunctionType
def run():
 assert SCOPE=='publication' and LOCAL
 proof=verified('residual_measure_early')
 assert proof['code']==sha(Path(core.__file__))
 _,e=history()
 x=read(old.ROOT/'queries.npz','packed','row')
 z=read(OUT/'early.npz')
 ids=z['ids'];n=len(ids)
 assert np.array_equal(z['row'],x['row'])
 p=np.load(D/'prints.npy',mmap_mode='r')
 assert sha(D/'prints.npy')==lb.FIVE
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.cuda.set_per_process_memory_fraction(.58);torch.set_grad_enabled(False)
 ref=torch.as_tensor(np.array(p),device='cuda');q=torch.as_tensor(x['packed'],device='cuda')
 inputs=e['t'],e['lig'],e['doc'],e['active'].astype('f')*2-1
 # Inject a pure right-hand side in a separate namespace without mutating the archived routine.
 # Keep the exact same RHS width for every solve to avoid precision drift from different GPU kernels.
 out=np.zeros((n,18,17),dtype='f')
 trials=[]
 for rep in range(4):
  def response(j,study,y,seed):return score_sign(j,study,y,seed+rep*10000019)
  fit=FunctionType(core.regress.__code__,dict(vars(core),score_sign=response),'repeat',core.regress.__defaults__)
  part=np.zeros((n,18,11),dtype='f')
  record=fit('exchange',inputs,ref,q,ids,None,part,-2)
  part[z['veto'].any(1)]=0
  trials.append(record)
  if not rep:out[:,:,:11]=part
  else:
   assert np.array_equal(part[:,:,:9],out[:,:,:9])
   out[:,:,9+2*rep:11+2*rep]=part[:,:,9:]
  del part
 record=trials[0]
 err=np.abs(out[:,:,:11].astype('f2').astype('f')-z['x'].astype('f'))
 stamp('agreement',float(err.max()),int((err!=0).sum()),err.size)
 assert err.max()==0
 assert record['exchanged']==proof['checks'][0]['exchanged']
 f=OUT/'paired.npz';pack(f,row=x['row'],extra=out[:,:,11:].astype('f2'))
 done('residual_repetitions',[f],code=sha(Path(__file__)),plan=sha(HERE/'PAIRING.md'),parent=sha(J/'residual_measure_early.json'),
   record=trials,max_error=float(err.max()),quantized_disagreement=int((err!=0).sum()))
if __name__=='__main__':
 with threadpool_limits(2):run()
