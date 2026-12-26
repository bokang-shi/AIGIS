"""Per-molecule six-view first-study prospects. No reference or stimulus other than the query."""
import numpy as np

CHANNEL=('align_event','complete_change','graph_priority','late_event','biological_event','contrast_event')
HISTORY='144014316052ff7471814d7cc4d5f05e21eb9d8634d01531834db729d4940852'
N=20429
RANK=1./np.arange(1.,185,dtype='f')**.62
def _choose(ids,score,top):
 idx=np.argsort(-score,kind='stable',axis=1)[:,:top]
 return np.take_along_axis(ids,idx,axis=1),np.take_along_axis(score,idx,axis=1)
def views(rows,top=12,batch=128):
 """Six [n,184] arrays by CHANNEL name, or a packed [n,6,184] integer tensor.

 Return top IDs and prior scores, shape [n,top]. No transfer fitting here.
 Ties resolve by the reviewed axis ID. Every distinct nominee participates.
 """
 a=np.stack([rows[k]for k in CHANNEL],1)if isinstance(rows,dict)else np.asarray(rows)
 if a.ndim!=3 or a.shape[1:]!=(6,184)or not len(a)or a.dtype.kind not in 'iu':
  raise ValueError('Expected six 184-slot integer nomination views')
 if not 1<=top<=184 or not 1<=batch<=1024:raise ValueError('Invalid budget or batch')
 forecasts=[];values=[]
 for lo in range(0,len(a),batch):
  q=a[lo:lo+batch]
  if q.min()<0 or q.max()>=N or (np.diff(np.sort(q,axis=2),axis=2)==0).any():
   raise ValueError('Invalid or duplicate protein nomination within one view')
  # A sorted union avoids any score contribution from other molecules.
  n=len(q);ix=np.arange(n,dtype='i4')[:,None,None]
  code=q.astype('i4')+N*ix
  distinct,inverse=np.unique(code,return_inverse=True)
  h=np.zeros((len(distinct),6),'f')
  h[inverse.reshape(code.shape),np.arange(6)[None,:,None]]=RANK
  core=h[:,[0,1,3]].mean(1)
  score=.50*core+.28*h.mean(1)+.22*h.max(1)
  row=distinct//N
  b=np.bincount(row);begin=np.r_[0,b.cumsum()[:-1]]
  position=np.arange(len(row))-begin[row]
  packed=np.full((n,b.max()),-1,'i4');weight=np.zeros(packed.shape,'f')
  packed[row,position]=distinct%N;weight[row,position]=score
  out,v=_choose(packed,weight,top)
  if out.min()<0:raise ValueError('Insufficient distinct nominations')
  forecasts.append(out);values.append(v)
 return np.concatenate(forecasts),np.concatenate(values)
def independent(folder,threads=2):
 """Load optional historical 2022–23 solo score. Use .solo(rows) on the model."""
 from joint_novel_api18 import Novel
 return Novel(folder,HISTORY,threads=threads)
