"""Fill disjoint historical analogue prefixes for artificial assay cold starts."""
from role_history18 import *
import time
@torch.inference_mode()
def search(rows,reg):
 full=make_index();block=exclusions(full)
 assert np.array_equal(full['origin'],reg['origin'])
 dev='cuda';torch.cuda.set_per_process_memory_fraction(.55)
 keep=torch.as_tensor(reg['keep'],device=dev)
 fp=signed_array(D/'prints.npy',FPRINT)[full['index']]
 x=torch.empty((5,len(fp),2048),device=dev,dtype=torch.float16)
 pop=torch.empty((5,len(fp)),device=dev)
 for i in range(0,len(fp),3072):
  x[:,i:i+3072],pop[:,i:i+3072]=unpack(torch.as_tensor(fp[i:i+3072],device=dev))
 result=[]
 for i in range(0,len(rows),128):
  sl=rows[i:i+128];loc=reg['origin'][sl];q=torch.as_tensor(loc,device=dev).long()
  for j in range(5):
   ab=(x[j][q]@x[j].T).float()
   s=ab/(pop[j,q,None]+pop[j,None,:]-ab).clamp_min_(1)
   if j==0:total=s.masked_fill_(s>=1.,-128.)
   else:total.add_(s)
   del ab,s
  total*=.2
  row,n=block(loc)
  total[torch.as_tensor(row,device=dev).long(),torch.as_tensor(n,device=dev).long()]=-2.
  accept=keep[torch.as_tensor(reg['fold'][sl],device=dev).long()]
  total.masked_fill_(~accept,-3.)
  val,ix=total.topk(192);pick=ix[:,:PREFIX];scores=val[:,:PREFIX]
  views=[]
  for j in range(5):
   match=(x[j][q,None]*x[j][pick]).sum(2,dtype=torch.float32)
   views.append(match/(pop[j,q,None]+pop[j][pick]-match).clamp_min_(1))
  view=torch.stack(views,2).half().float()
  focus=.45*view[:,:,0]+.30*view.max(2).values+.25*view.mean(2)
  assert torch.all(accept.gather(1,pick))and scores.min()>0
  result.append((pick.int().cpu().numpy(),scores.half().cpu().numpy(),focus.half().cpu().numpy()))
  if i%5120==0:stamp('re-searched',i,len(rows))
 return tuple(map(np.vstack,zip(*result)))
def run():
 label='role_prefix'
 if (J/(label+'.json')).is_file():verified(label);return
 tic=time.time();reg=setup_roles();n=len(reg['origin']);block=exclusions(make_index())
 final={'index':np.zeros((n,PREFIX),'i4'),'sim':np.zeros((n,PREFIX),'f2'),'focus':np.zeros((n,PREFIX),'f2')}
 counts=np.empty(n,'i4')
 for i,u in batches():
  sl=slice(i,i+len(u['origin']))
  assert np.array_equal(u['origin'],reg['origin'][sl])
  keep=reg['keep'][reg['fold'][sl,None],u['index']];counts[sl]=keep.sum(1)
  col=np.argsort(~keep,kind='stable')[:,:PREFIX]
  for k,t in final.items():t[sl]=np.take_along_axis(u[k],col,1)
 missing=np.flatnonzero(counts<PREFIX)
 # Assess exact search equivalence on covered samples as well as the sparse tail.
 probe=np.random.default_rng(SEED_ROLE+3).choice(np.flatnonzero(counts>=PREFIX),1024,False)
 fixes=search(np.r_[missing,probe],reg)
 for (k,t),x in zip(final.items(),fixes):
  if k=='sim':np.testing.assert_array_equal(t[probe],x[len(missing):])
  t[missing]=x[:len(missing)]
 for i in range(0,n,512):
  sl=slice(i,i+512);a,b=block(reg['origin'][sl]);u=final['index'][sl]
  assert reg['keep'][reg['fold'][sl,None],u].all()
  assert not np.isin(a.astype('i8')*len(reg['keep'][0])+b,
    (np.arange(len(u),dtype='i8')[:,None]*len(reg['keep'][0])+u).ravel()).any()
 assert np.all(np.diff(final['sim'],axis=1)<=0)and final['sim'].min()>0
 assert np.all(np.diff(np.sort(final['index'],axis=1),axis=1)>0)
 f=O/'episodes/role/analogs.npz';save(f,**final,**reg,available=counts,donors=DONORS)
 done(label,[f],masks=4,prefix=PREFIX,query_count=n,refill=len(missing),exact_check=len(probe),seconds=time.time()-tic,
      seed=SEED_ROLE,source=DONORS,code=sha(Path(__file__)),assignment=sha(Path(__file__).with_name('role_history18.py')))
if __name__=='__main__':run()

