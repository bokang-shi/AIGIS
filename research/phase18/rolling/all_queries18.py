"""Forecast the unseen-at-cutoff protein pool for every eligible molecule.

Reads immutable historical inputs, frozen model weights and the lagged control
only. The prior conditional forecasts are checked AFTER constructing the orders.
"""
from horizon_counter18 import *
METHODS=('original','calendar','standard','weighted','adjusted','contrasted')
FEATURES=(*COLUMNS,'residual','specific','deviation','clock')
BLOCKS=STEPS[:-1]
@torch.inference_mode()
def create(g):
 day=g.date
 name='rolling_queries_'+day
 if (J/(name+'.json')).exists():
  assert verified(name)['code']==sha(Path(__file__))
  return
 h=verified('horizon_counter_'+day)
 nets,models=networks(g);clock,source=prior(g)
 assert h['forecast']==source and h['models']==models and h['axis']==REV
 ref=read(O/'first_study'/day/'reference.npz')
 control={k:torch.as_tensor(ref[k],device=g.dev)for k in nets}
 assert np.array_equal(clock.cpu().numpy(),ref['clock'])
 t=asset('horizon_support_'+day,'molecular.npz','origin','ids','x')
 orig=t['origin'];n=len(orig)
 assert not np.intersect1d(orig,ref['sources']).size
 rows=prep(g,t['x'],t['ids'],mmap(D/'molecule.npy',OLDVEC)[orig]);del t
 ids=np.empty((n,16),dtype='i2');rks=np.empty((n,16,len(METHODS)),dtype='u1')
 features=np.empty((n,16,len(FEATURES)),dtype='f2')
 for start in range(0,n,96):
  idx=slice(start,min(n,start+96))
  z,arms=surfaces(g,rows,idx,clock,nets,control)
  top={k:choose(arms[k],16)for k in METHODS}
  pool=slate(top,16)
  ids[idx]=g.target[pool].short().cpu().numpy()
  features[idx]=torch.stack([z[k].gather(1,pool)for k in FEATURES],2).half().cpu().numpy()
  enum=torch.arange(1,17,device=g.dev)[None,None,:]
  rks[idx]=torch.stack([((a[:,None,:]==pool[:,:,None])*enum).sum(2)for a in top.values()],2).byte().cpu().numpy()
  if start==0:
   p=torch.tensor([0,2,5,13,37,2,0],device=g.dev)
   u,v=surfaces(g,rows,p,clock,nets,control)
   assert all(torch.allclose(v[k],arms[k][p],rtol=0,atol=.003)for k in METHODS)
   assert torch.equal(slate({k:choose(v[k],16)for k in METHODS},16),pool[p])
  if start%4800==0:stamp(day,start,n,round(torch.cuda.max_memory_allocated()/2**20))
 assert np.isfinite(features).all()and (np.diff(np.sort(ids,1),axis=1)>0).all()
 assert g.risk[ids].all()and rks.any(2).all()
 check=read(O/'first_study'/day/'orders.npz','ix','origin','diverse')
 assert np.array_equal(orig[check['ix']],check['origin'])
 same=ids[check['ix']]==check['diverse'][:,:16]
 stamp('conditional replay',day,same.sum(),same.size,np.nonzero(~same)[0][:5])
 assert same.mean()>.999
 f=O/'rolling'/day/'all.npz'
 save(f,origin=orig,ids=ids,x=features,cols=np.array(FEATURES),ranks=rks,methods=np.array(METHODS),risk=g.risk)
 done(name,[f],axis=REV,scope=SCOPE,n=n,code=sha(Path(__file__)),models=models,
      parent=sha(J/('horizon_counter_'+day+'.json')),counter_code=sha(Path(sys.modules['horizon_counter18'].__file__)),
      source=pins()['horizon_support_'+day],replay=[int(same.sum()),same.size])
if __name__=='__main__':
 setup()
 for day in BLOCKS:
  create(build(day));gc.collect()
