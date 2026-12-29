"""Target-conditional full kernel regression, with paired within-study randomization."""
from paths18 import *
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/d)for d in ('chemistry','renewal')]
from timeline_features18 import history,BANK,ASSAY,GUARD
import linked_bank18 as lb
import roster18 as old
import torch,gc
OUT=R/'residual'
PLAN=sha(HERE/'PLAN.md')
N=20429
COLS=('count','prior','variable','studies','nearest','mass','fit','overall','within','exchange','permutation')
def pack(p,**kw):
 q=tmp(p)
 with q.open('wb')as stream:np.savez_compressed(stream,**kw)
 q.replace(p)
def project(a,b):
 # Unpack only the current receptor and a bounded block of queries.
 # Every bit dot product is an exact integer before division.
 out=None
 for k,w in enumerate((.36,.18,.18,.14,.14)):
  i=a[k]@b[k].T
  i=i.float()
  v=i/(a[k].sum(1,dtype=torch.float32)[:,None]+b[k].sum(1,dtype=torch.float32)[None]-i).clamp_min(1.)
  if out is None:out=w*v
  else:out.add_(v,alpha=w)
 return out
def polynomial(x):
 v=x.square()
 return .5*x+.25*v+.25*v.square()
def targets(ids):
 u,counts=np.unique(ids,return_counts=True)
 a=np.argsort(ids.ravel(),kind='stable');b=np.r_[0,np.cumsum(counts)]
 return {i:a[b[k]:b[k+1]]for k,i in enumerate(u)}
def fold_rows(x):
 return np.unravel_index(x[0],x[1])
def score_sign(j,study,y,seed):
 # One task per protein, inverse index joins multiple reports per ligand.
 # Study is a single source document for history, the precomputed linked report
 # label on canonical 2024 representatives for the recent window.
 ix,group,count=np.unique(study,return_inverse=True,return_counts=True)
 group=group.ravel()
 a=np.bincount(group,weights=y)
 mean=a/count
 z=y.copy();rng=np.random.default_rng(seed)
 variable=np.flatnonzero((np.abs(a)<count)&(count>1))
 for u in variable:
  loc=np.flatnonzero(group==u);z[loc]=y[rng.permutation(loc)]
 assert np.array_equal(np.bincount(group,weights=z),a)
 src,m,c=np.unique(j,return_inverse=True,return_counts=True);m=m.ravel()
 # Repeat measurements are averaged before fitting.
 center=y.mean()
 rhs=np.stack([np.ones(len(y)),y-center,y-mean[group],z-center,z-mean[group]],1)
 v=np.zeros((len(src),5),'d');np.add.at(v,m,rhs)
 v/=c[:,None]
 concentration=np.bincount(m,weights=np.log1p(count[group]))/c
 penalty=.58+.12*concentration
 return src,v,penalty,(np.log1p(len(src)),center,count[variable].sum()/len(y),np.log1p(len(ix))),len(variable),int((z!=y).sum())
def regress(mode,refdata,ref,queries,ids,fold,ready,slot,backend='cuda',probe=False):
 d=torch.device(backend)
 def index(a):return torch.as_tensor(a,dtype=torch.long,device=d)
 dtype=torch.float16 if backend=='cuda'else torch.float32
 lookup=torch.as_tensor(np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1),device=d,dtype=dtype)
 def bits(p,idx):
  x=p[index(idx)]
  return lookup[x.long()].reshape(len(x),5,2048).transpose(0,1).contiguous()
 def tensor(a):return torch.as_tensor(a,dtype=torch.float32,device=d)
 # Strip contradictory records before assigning the response labels.
 t,j,study,y=refdata
 assert (np.abs(y)==1).all()
 offers=targets(ids);bank=targets(t)
 tags=sorted(set(offers)&set(bank),key=lambda a:-len(bank[a]))
 worst=0.;disagree=0;variable=0;n=0;fits=0;checked=False;largest=0
 ti=time.time()
 for k,key in enumerate(tags):
  rows=bank[key];loc=offers[key];q,r=np.unravel_index(loc,ids.shape)
  y0=y[rows]
  ix,v,penalty,values,cells,changed=score_sign(j[rows],study[rows],y0,336917+int(key)*101+slot)
  variable+=cells;disagree+=changed;largest=max(largest,len(ix))
  if probe and k>=6:break
  a=bits(ref,ix)
  # Use blocks with no cross-query dependence. Solve using an SPD Cholesky factor.
  device_kernel=torch.empty((len(ix),len(ix)),device=d,dtype=torch.float32)
  for i in range(0,len(ix),640):
   sl=slice(i,i+640);device_kernel[sl]=polynomial(project(a[:,sl],a))
  device_kernel.diagonal().add_(tensor(penalty))
  b=tensor(v)
  lower=torch.linalg.cholesky(device_kernel)
  alpha=torch.cholesky_solve(b,lower)
  residual=(device_kernel@alpha-b).abs().amax().item()
  worst=max(worst,residual)
  assert np.isfinite(residual)and residual<.0035,(key,len(ix),residual)
  del lower,device_kernel,b
  for i in range(0,len(q),640):
   sl=slice(i,i+640);z=bits(queries,q[sl]);x=project(z,a)
   phi=polynomial(x)
   out=torch.cat([x.max(1,keepdim=True).values,x.pow(4).sum(1,keepdim=True).log1p(),phi@alpha],1)
   if (not checked and len(ix)<=315 and len(q)>3 and len(ix)>30)or(probe and i==0 and k==0):
    pick=index(np.array([2,1,2,0]));small=project(z[:,pick].float(),a.float())
    assert torch.allclose(small,x[pick],rtol=0,atol=.0000004)
    assert (polynomial(small)@alpha-out[pick,2:]).abs().max().item()<.00007
    if len(ix)<=315:
     base=polynomial(project(a.float(),a.float())).double().cpu().numpy()
     alpha0=np.linalg.solve(base+np.diag(penalty),v)
     np.testing.assert_allclose(alpha0,alpha.double().cpu().numpy(),rtol=0,atol=.00004)
    checked=True
   ready[q[sl],r[sl],:4]=values
   ready[q[sl],r[sl],4:]=out.cpu().numpy()
   del z,x,phi,out
  fits+=1;n+=len(q);del a,alpha
  if k in (0,30,200,500,1000):stamp(mode,slot,k,len(ix),n,round(time.time()-ti,2))
 assert fits>0 and checked
 return dict(fits=fits,max_residual=worst,variable_cells=variable,exchanged=disagree,addresses=n,max_donors=largest,slot=slot)
def collisions(q,refs):
 mask=np.zeros((len(q),5),bool)
 for k in range(5):
  a=np.ascontiguousarray(q[:,k]);b=np.ascontiguousarray(refs[:,k])
  mask[:,k]=a.any(1)&np.isin(a.view('V256').ravel(),b.view('V256').ravel())
 return mask
def main(probe):
 assert LOCAL and SCOPE=='publication'
 assert torch.cuda.is_available()
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.cuda.set_per_process_memory_fraction(.66)
 torch.set_num_threads(2);torch.set_grad_enabled(False)
 old.expect('history');old.expect('screen')
 x=read(old.ROOT/'queries.npz','packed','fold','train_group','row')
 ids=read(old.ROOT/'neighbour.npz','real_id')['real_id']
 assert ids.shape==(44235,18)and (x['fold']<0).sum()==21941
 fp=torch.as_tensor(x['packed'],device='cuda')
 ti=time.time()
 for mode in ('early','recent'):
  tag='residual_measure_'+mode
  if not probe and (J/(tag+'.json')).exists():
   assert verified(tag)['code']==sha(Path(__file__));continue
  ready=np.zeros((*ids.shape,len(COLS)),'f')
  controls=[]
  if mode=='early':
   _,e=history()
   f=D/'prints.npy';assert sha(f)==lb.FIVE
   p=np.load(f,mmap_mode='r')
   veto=collisions(x['packed'],p[np.unique(e['lig'])])
   ref=torch.as_tensor(np.array(p),device='cuda')
   y=e['active'].astype('f')*2-1
   inputs=e['t'],e['lig'],e['doc'],y
   controls.append(regress(mode,inputs,ref,fp,ids,x['fold'],ready,-2,probe=probe))
   ready[veto.any(1)]=0
   del e,p,ref
  else:
   reg=read(old.ROOT/'update.npz')
   ref=torch.as_tensor(reg['packed'],device='cuda')
   veto=np.zeros((len(ids),5),bool)
   for f in ([0]if probe else [0,1,2,3,4,5,6,-1]):
    allow=(reg['assignment'][reg['reference']]!=f)&(reg['labels']!=0)
    loc=np.flatnonzero(x['fold']==f)
    if f!=-1:
     assert not np.intersect1d(x['train_group'][loc],reg['block'][reg['assignment']!=f]).size
    else:assert not collisions(x['packed'][loc],reg['packed']).any()
    inputs=tuple(reg[k][allow]for k in ('targets','reference','study','labels'))
    result=np.zeros((len(loc),18,len(COLS)),'f')
    controls.append(regress(mode,inputs,ref,fp[torch.as_tensor(loc,device='cuda')],ids[loc],None,result,f,probe=probe))
    ready[loc]=result;del result
   del reg,ref
  stamp(mode,round(time.time()-ti,1),controls[0],int(veto.any(1).sum()),torch.cuda.max_memory_allocated()/2**20)
  if probe:continue
  assert np.isfinite(ready).all()
  p=OUT/(mode+'.npz')
  pack(p,ids=ids,row=x['row'],x=ready.astype('f2'),cols=np.array(COLS),veto=veto)
  done(tag,[p],plan=PLAN,code=sha(Path(__file__)),checks=controls,bank=BANK,study=ASSAY,guard=GUARD,
    prints=lb.FIVE,registered=sha(old.mark('history')),ranked=sha(old.mark('screen')),veto=int(veto.any(1).sum()))
  del ready;gc.collect()
if __name__=='__main__':
 with threadpool_limits(2):main('--probe'in sys.argv)
