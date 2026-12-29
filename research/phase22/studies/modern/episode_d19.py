"""Cross-drug response discrimination. Isolated driver, historical evidence only."""
import argparse
import numpy as np
import torch
from torch.nn import functional as F
import response_train19 as train
from response_head19 import Predictor,T
from response_design19 import get_rows
ARMS=['withinD','acrossD','hybridD']
extra_n=96
base_batch=train.batch
base_data=train.dataset
def make(rows,key,common,rng):
 # Unambiguous treatment class even after pooling reports.
 h=np.flatnonzero(rows.y!=0)
 group=key[h]*rows.n+rows.m[h]
 _,code,n=np.unique(group,return_inverse=True,return_counts=True)
 code=code.ravel();signed=np.bincount(code,weights=rows.y[h])
 h=h[np.abs(signed[code])==n[code]]
 cells=np.stack([key[h],rows.doc[h],rows.m[h]],axis=1)
 _,where=np.unique(cells,axis=0,return_index=True)
 h=h[where]
 plane=np.c_[key[h],rows.doc[h]] if common else key[h,None]
 keys,group=np.unique(plane,return_inverse=True,axis=0);group=group.ravel()
 pos=rows.y[h]>0
 cnt=np.bincount(group*2+pos,minlength=2*len(keys)).reshape(-1,2)
 j=np.flatnonzero(cnt.min(1)>0)
 ord0=h[np.argsort(group*2+pos)]
 first=np.r_[0,cnt.ravel().cumsum()[:-1]].reshape(-1,2)
 # Sample a large reservoir per observed axis. For the within-document
 # rule the proposal gives every eligible document the same chance.
 order=np.repeat(j,max(12,360000//len(j)))
 address=first[order]+(rng.random((len(order),2))*cnt[order]).astype('i8')
 a,b=ord0[address].T
 mask=(rows.m[a]!=rows.m[b])&(rows.scaffold[rows.m[a]]!=rows.scaffold[rows.m[b]])
 mask&=(rows.doc[a]==rows.doc[b])==common
 a=a[mask];b=b[mask]
 assert np.all(rows.y[a]<0)and np.all(rows.y[b]>0)
 assert np.all(key[a]==key[b])and np.all(rows.doc[a]>=0)
 table=np.column_stack([rows.m[b],rows.m[a],rows.t[a],rows.e[a]]).astype('i4')
 assert len(table)>1000
 idx=key[a].argsort()
 vec,ix,num=np.unique(key[a][idx],return_index=True,return_counts=True)
 return table[idx],vec,ix,num
def design(rows):
 rng=np.random.default_rng(823353)
 key=rows.t+T*rows.e
 banks=[make(rows,key,h,rng)for h in (True,False)]
 joint=np.intersect1d(banks[0][1],banks[1][1])
 assert len(joint)>=30
 options=[]
 for entries,v,ix,n in banks:
  q=np.searchsorted(v,joint)
  np.testing.assert_array_equal(v[q],joint)
  options.append((entries,ix[q],n[q]))
 train.say('EPISODES',len(joint),[len(t[0])for t in options],len(np.unique(joint%T)))
 return options
def data(strict):
 assert not strict
 d=base_data(strict);raw=get_rows(strict)
 assert len(raw.m)==len(d.attrs)
 np.testing.assert_array_equal(raw.t,d.attrs[:,0])
 np.testing.assert_array_equal(raw.y,d.attrs[:,-1])
 d.sample_drugs=design(raw)
 return d
def batch(z,order,size,steps,rng,device,extra):
 # Only the added contrast has its own random stream. The original shuffle and
 # all existing batches are identical between arms.
 local=np.random.default_rng(314861+int(order[0]))
 n=4 if extra<16 else extra_n
 j=local.integers(len(z.sample_drugs[0][1]),size=(steps,n))
 v=local.random(j.shape)
 both=[]
 for entries,first,num in z.sample_drugs:
  both.append(entries[first[j]+(num[j]*v).astype('i8')])
 np.testing.assert_array_equal(both[0][:,:,2:],both[1][:,:,2:])
 sub=both[0]if ACTIVE=='withinD'else both[1]if ACTIVE=='acrossD'else np.where((np.arange(n)%2)[None,:,None]==0,*both)
 ids=train.tensor(sub.astype('i8'),device)
 for s,(x,m,lab,pair)in enumerate(base_batch(z,order,size,steps,rng,device,extra)):
  a,b,t,e=ids[s].T
  assert m+len(pair[0][0])+2*len(pair[1][0])==len(x)
  yield torch.cat([x,z.fp[a],z.fp[b]]),m,lab,(pair,(t,e))
class Episodic(Predictor):
 def loss(self,pred,n,labels,comparisons):
  old,(t,e)=comparisons
  value,stat=super().loss(pred,n,labels,old)
  # Only decode the additional comparisons. The earlier losses index
  # the original training rows and the original two unaltered allocations.
  m=len(t);tail=tuple(y[-2*m:]for y in pred)
  obs,shared,mu,sigma=self.decode(tail)
  ix=torch.arange(m,device=t.device)
  def pair(v):
   h=v[ix,t]-v[ix+m,t]
   a=F.softplus(-h)
   if self.arm=='hybridD':
    # Half ordinary expectation, half error emphasis with bounded influence.
    w=(.1+torch.sigmoid(-h.detach()))
    return .5*a.mean()+.5*torch.sum(w*a)/torch.sum(w)
   return a.mean()
  endpoint=mu[torch.arange(2*m,device=t.device),e.repeat(2)]
  obj=value+.72*pair(1.35*shared)+.38*pair(1.35*endpoint)+.14*pair(obs[:,1]-obs[:,0])
  return obj,torch.cat([obj.detach().reshape(1),stat[1:]])
def main():
 global ACTIVE
 p=argparse.ArgumentParser()
 p.add_argument('--seed',type=int,default=731921)
 p.add_argument('--smoke',action='store_true')
 p.add_argument('--arms',default=','.join(ARMS))
 opt=p.parse_args()
 assert opt.seed in (731921,832367,901213)
 train.ARMS=ARMS
 train.CODE=train.CODE+['EPISODIC_RESPONSE.md','episode_d19.py']
 train.Predictor=Episodic;train.dataset=data;train.batch=batch
 if not opt.smoke:
  assert torch.cuda.is_available()
  torch.set_float32_matmul_precision('highest')
  torch.cuda.set_per_process_memory_fraction(.60)
 device='cpu'if opt.smoke else 'cuda'
 torch.set_num_threads(int(train.os.environ.get('THREADS','3')));torch.set_num_interop_threads(1)
 with train.threadpool_limits(limits=2):
  z=train.history(data(False),device,opt.smoke)
  for ACTIVE in opt.arms.split(','):
   assert ACTIVE in ARMS
   train.train(z,ACTIVE,opt.seed,opt.smoke,device)
   train.gc.collect()
   if not opt.smoke:torch.cuda.empty_cache()
if __name__=='__main__':main()
