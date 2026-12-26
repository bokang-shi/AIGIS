"""Construct and test the complete historical competition against the frozen point scorer."""
from paths18 import *
from threadpoolctl import threadpool_limits
import torch,gc
from types import SimpleNamespace as NS
import bank18 as bank
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/n)for n in ('renewal','chemistry')]
import kernel18 as kn
import roster18 as ro
import timeline_features18 as tf
import linked_bank18 as lb
DEST=R/'arena'
def snap(k):
 verified(k);return sha(J/(k+'.json'))
def history_sign(course):
 _,e=tf.history();scale=int(e['lig'].max())+1
 address=e['t'].astype('i8')*scale+e['lig']
 distinct,j,count=np.unique(address,return_inverse=True,return_counts=True)
 y=np.bincount(j.ravel(),weights=e['active'])
 status=np.where(y==count,1,np.where(y==0,-1,0)).astype('i1')
 offset=course['earlier_offset'];known=np.repeat(np.arange(bank.N),np.diff(offset));pos=course['earlier_rows']
 assert np.array_equal(distinct,known*scale+pos)
 return status
def inputs():
 assert SCOPE=='publication'and LOCAL and __debug__
 for tag in ('history','screen'):ro.expect(tag)
 pins={k:snap(k)for k in ('residual_measure_early','residual_decisions','residual_frozen')}
 pins.update({k:sha(ro.mark(k))for k in ('history','screen')})
 data=read(ro.ROOT/'queries.npz')
 recent=read(ro.ROOT/'update.npz')
 course=read(R/'residual/course.npz')
 narrower=read(ro.ROOT/'neighbour.npz','real_id','real_feature')
 signed=read(R/'residual/early.npz','veto','ids','x','row')
 assert np.array_equal(data['row'],signed['row'])and np.array_equal(narrower['real_id'],signed['ids'])
 assert data['fit_row'].max()<22294 and (data['fold']>=0).sum()==22294 and (data['fold'][22294:]<0).all()
 assert np.array_equal(np.flatnonzero(recent['known']),np.flatnonzero(np.diff(course['earlier_offset'])))
 for f in range(7):
  idx=np.flatnonzero(data['fold']==f)
  assert not np.intersect1d(data['train_group'][idx],recent['block'][recent['assignment']!=f]).size
 assert sha(D/'prints.npy')==lb.FIVE
 sign=history_sign(course)
 return NS(data=data,recent=recent,older=course,narrow=narrower,signed=signed,veto=signed['veto'].any(1),
    raw=np.load(D/'prints.npy',mmap_mode='r'),sign=sign,n=22294,pins=pins)
def settings():
 torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.79)
@torch.no_grad()
def assemble(a,quick=False):
 d=a.data
 idx=np.r_[np.arange(0,100),np.arange(a.n,a.n+60)]if quick else slice(None)
 fp=d['packed'][idx];v=d['slate'][idx]
 b=bank.stem(a.recent['known'],a.recent['targets'],v)
 stamp('competition',len(fp),b.width,b.earlier,b.fresh,torch.cuda.memory_allocated()/2**30)
 t0=time.time()
 bank.historic(b,fp,a.raw,a.older,a.sign,a.veto[idx],stamp)
 bank.refresh(b,fp,a.recent,d['fold'][idx],kn,stamp)
 ids=a.narrow['real_id'][idx]
 b.small=bank.address(b,ids)
 q=torch.arange(len(fp),device=b.device)
 on=b.raw[q[:,None],b.small].cpu().numpy()
 past=a.signed['x'][idx,:,:9]
 recent=a.narrow['real_feature'][idx].astype('f')/2048.
 err=np.abs(on[:,:,:9].astype('f')-past.astype('f'))
 err1=np.abs(on[:,:,bank.PAST:bank.PAST+bank.RECENT].astype('f')-recent.astype('f2').astype('f'))
 stamp('historical delta',err.max(),int((err>0).sum()),'recent',err1.max(),int((err1>0).sum()))
 assert np.max(err)<.002 and np.max(err1)<.002
 assert torch.gather(b.valid,1,b.small).all()and (b.valid.sum(1)>=b.earlier).all()
 for i in range(0,len(fp),1000):assert torch.isfinite(b.raw[i:i+1000]).all()
 assert (b.ids[:,b.earlier:]<bank.N).all()
 info=dict(molecules=b.n,proteins=b.earlier,max_width=b.width,new=b.fresh,opportunities=int(b.valid.sum().item()),
     maxerr=float(err.max()),newerr=float(err1.max()),seconds=time.time()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20)
 stamp('verified',info)
 return b,info
if __name__=='__main__':
 with threadpool_limits(2):
  settings();a=inputs();b,m=assemble(a,'--short'in sys.argv)
