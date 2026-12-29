"""Raw molecular nearest-neighbour candidate stream, fitted without target outcomes.

Uses full vectors, recomputes statistics from allowed historical chemistry for
each role, vetoes every source document and chemical/scaffold overlap in
the historical queries. Development labels are never opened in this worker.
"""
from series_common18 import *
BASE=O/'metric'
TAG='common_isotropic'
def vote(model,index,sim):
 # Normalize the metric range, sharpening the top of the vote. Filtered folds
 # have their own donor tables, with no row for held-only ligands.
 a=((sim.astype('f')+1.)*.50).clip(1.e-3,1.)
 b=a
 return evidence(model,index,a,b)
def block_search(u,y,loc,blocker,ref,chunk=256):
 all_ids=[];all_vals=[]
 for j,a in enumerate(u.split(chunk)):
  rows=slice(j*chunk,j*chunk+len(a))
  score=a@y.T
  if blocker:
   i,k=blocker(loc[rows])
   score[torch.as_tensor(i,device=u.device).long(),torch.as_tensor(k,device=u.device).long()]=-2.
   score[:,~ref]=-2.
  best,near=score.topk(PREFIX)
  assert best.min()>-1. and best.max()<1.0001
  all_ids.append(near.int().cpu().numpy());all_vals.append(best.float().cpu().numpy())
  del score
 index=np.concatenate(all_ids);sim=np.concatenate(all_vals)
 if blocker:
  for i in range(0,len(index),256):
   z=index[i:i+256]
   left,right=blocker(loc[i:i+len(z)])
   assert not np.isin((np.arange(len(z),dtype='i8')[:,None]*len(y)+z).ravel(),
    left.astype('i8')*len(y)+right).any()
 assert ref[torch.as_tensor(index,device=u.device).long()].all()
 return index,sim
def candidates(name,fold,raw,y,m,mat,reg,model,blocked,tic):
 f=BASE/TAG/f'{name}_{fold}.npz'
 if name=='training':
  row=np.flatnonzero(reg['fold']==fold);loc=reg['origin'][row]
  assert len(np.unique(loc))==len(row)
 else:
  assert fold==4
  row=np.arange(PANELS_LATE[name][1],dtype='i4');loc=row
 if f.exists():
  z=read(f,'origin','code','loader');assert np.array_equal(z['origin'],loc)and str(z['code'])==sha(Path(__file__)) and str(z['loader'])==sources()['loader']
  return f
 allow=torch.as_tensor(reg['keep'][fold],device=y.device)
 assert np.array_equal(np.diff(model['offset'])>0,reg['keep'][fold])
 test=None if blocked else late(name)
 pieces=[]
 for start in range(0,len(loc),4096):
  ix=loc[start:start+4096];which=torch.as_tensor(ix,device=y.device).long()
  a=y[which]if blocked else transform(test[which],m,mat)
  index,sim=block_search(a,y,ix,blocked,allow)
  if start==0:
   # Exhaustive verification of the actual uncompressed covariates and order.
   check=a[:8]@y.T
   if blocked:
    left,right=blocked(ix[:8]);check[torch.as_tensor(left,device=y.device).long(),torch.as_tensor(right,device=y.device).long()]=-2.
    check[:,~allow]=-2.
   values,idx=check.topk(PREFIX)
   np.testing.assert_allclose(sim[:8],values.cpu().numpy(),atol=4e-6)
   assert np.max(abs(check.gather(1,torch.as_tensor(index[:8],device=y.device).long()).cpu().numpy()-sim[:8]))<5.e-6
   del check
  a_id,feat=vote(model,index,sim)
  assert np.all(reg['bank'][fold,a_id]|(a_id<0))
  pieces.append((a_id,feat,index,sim.astype('f2')))
  if start%24576==0:stamp(name,fold,start,len(loc),md(),round(time.time()-tic,1))
 t,u,j,s=map(np.concatenate,zip(*pieces))
 save(f,ids=t,direct=u,index=j,sim=s,origin=loc,position=row,fold=fold,loader=sources()['loader'],code=sha(Path(__file__)))
 return f
@torch.inference_mode()
def run():
 assert LOCAL and SCOPE=='publication'
 if (J/(TAG+'.json')).is_file():verified(TAG);return
 tic=time.time();torch.cuda.set_per_process_memory_fraction(.69)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.set_num_threads(2)
 reg,block=filter_registry()
 h=clean_history();x=loadraw();files=[]
 for i in (4,0,1,2,3):
  f=(M/'metric'/TAG/f'whitening_{i}.npz');k=reg['keep'][i]
  subjects=DOMAINS if i==4 else ('training',)
  if f.exists():
   q=read(f);assert str(q['loader'])==sources()['loader'] and np.array_equal(q['allowed'],k)
   m=torch.as_tensor(q['mean'],device=x.device);mat=torch.as_tensor(q['transform'],device=x.device)
  else:
   m,mat=whitening(x,torch.as_tensor(np.flatnonzero(k),device=x.device))
   save(f,mean=m.cpu().numpy(),transform=mat.cpu().numpy(),allowed=k,loader=sources()['loader'])
  y=torch.empty_like(x)
  for u,v in zip(x.split(4096),y.split(4096)):v.copy_(transform(u,m,mat))
  files.append(f)
  stamp('transformed',i,k.sum(),md(),round(time.time()-tic,1))
  donor=donor_table(h,reg['bank'][i],len(x))
  for name in subjects:files.append(candidates(name,i,x,y,m,mat,reg,donor,block if i<4 else None,tic))
  del y
 done(TAG,files,dependencies=sources(),seconds=time.time()-tic,code=sha(Path(__file__)),inputs=WIDTH,precision='float32')
if __name__=='__main__':
 with threadpool_limits(limits=2,user_api='blas'):run()
