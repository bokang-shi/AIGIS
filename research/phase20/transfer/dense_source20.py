"""Assemble registered ligand fields and receptor edges. No forecasts or late labels."""
from select_field20 import geometry
from scales20 import *

SHELF=DST.parent/'dense_a'
WEIGHT=MODEL.parent/'dense_a'
SCRATCH=FAST.parent/'dense_a'
GRID=SCRATCH/'calendar.npy'
KIND=('all','permuted','sequence','regions','function','random','isometry')
WIDTH=15
def readerkey():
 return {k:io.sha(HERE/k)for k in ['cxcontract19.py','scales20.py','select_field20.py','dense_source20.py']}
def sourceblock(k):
 plan=io.pin(DATA/f'source{k}.json',FILES[k])
 assert plan['scale']==2048 and plan['slot']==k and not plan['pilot'] and plan['parent']==REG
 assert plan['check']['errors']==0 and plan['targets']==io.sig(meta['targets'])
 with np.load(io.verified(DATA/f'source{k}.npz',plan['archive']))as block:
  loc=block['loc']
  assert plan['roster']==io.sig(meta['row'][loc]) and plan['address']==io.sig(loc)
  assert (loc>=0).all()and (loc<ALL).all() and len(np.unique(loc))==plan['rows']==len(loc)
  x=np.empty((len(loc),N,3,WIDTH),dtype='u2')
  for j,key in enumerate(CHANNEL):
   a=block[key];assert a.shape==(WIDTH,len(loc),N)and a.dtype==np.uint16
   assert (a[1:3]<=a[0:1]).all()
   x[:,:,j]=np.moveaxis(a,0,-1)
   del a
  path=SCRATCH/f'slot{k}.npy'
  sig=io.write(path,lambda p:save(p,x))
  io.say('verified',k,len(loc),sig)
  return loc,sig
def save(path,x):
 with path.open('wb')as o:np.save(o,x,allow_pickle=False)
def edges():
 reg=io.pin(BANK/'registry.json',REG)
 q=io.npfile(io.verified(BANK/'past.npz',reg['files']['past']),'target sign')
 g=np.bincount(q.target[q.sign>0],minlength=N);assert len(g)==N
 data=protein(meta)
 graph,perm=geometry(NS(**data),g)
 out=dict(permutation=perm,support=g)
 for name in KIND:
  a=graph[name];b=a.matrix.toarray().astype('f')
  assert (b.diagonal()==0).all()and (b>=0).all()and b.sum(1).max()<1.0001
  out['edge_'+name]=b
  out['peak_'+name]=a.sim.max(1).astype('f')
 assert (perm!=np.arange(N)).all()
 return out
def read_meta():
 card=read(SHELF/'source.json')
 assert card['functions']==readerkey()and card['pins']==FILES and not card['forecast_outcomes']
 a=io.npfile(io.verified(SHELF/'meta.npz',card['metadata']),'row targets groups exclude earlier fold training_groups')
 return a,card
def run():
 global meta
 for path in (SHELF,WEIGHT,SCRATCH):path.mkdir(parents=True,exist_ok=True)
 meta=prepare()
 with ProcessPoolExecutor(max_workers=min(12,THREADS),mp_context=mp.get_context('fork'))as pool:
  parts=pool.map(sourceblock,range(12))
  graph=edges()
  parts=list(parts)
 loc=np.concatenate([i for i,h in parts])
 assert np.array_equal(np.sort(loc),np.arange(ALL))
 h=io.store(SHELF/'meta.npz',**meta)
 e=io.store(SHELF/'edges.npz',**graph)
 p=io.store(SHELF/'roster.npz',**{f'slot{k}':v for k,(v,h_)in enumerate(parts)})
 message=dict(functions=readerkey(),pins=FILES,metadata=h,edges=e,roster=p,forecast_outcomes=False,
              blocks=[h_ for _,h_ in parts],shape=[ALL,N,3,WIDTH],unit=2048,bank=REG)
 io.say('DENSE ARCHIVE',io.note(SHELF/'source.json',message))
if __name__=='__main__':
 with threadpool_limits(1):run()
