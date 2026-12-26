"""Merge exact global Joint nominations from disjoint recipient shards, without outcomes."""
from series_capture_worker18 import *
def directory(mode):return root()/'offers'/mode
def merged(ids,score,axis,graph,name,method):
 valid=ids>=0
 assert valid.shape==score.shape==(len(graph.rows),depths(name)[method])
 assert np.isfinite(score).all()
 assert not ((~valid[:,:-1])&valid[:,1:]).any()and np.array_equal(valid,score>FLOOR)
 assert (score[:,:-1]>=score[:,1:]).all()
 for lo in range(0,len(ids),1024):
  selected=ids[lo:lo+1024];s=score[lo:lo+1024]
  a=np.sort(selected,axis=1)
  assert not ((a[:,1:]==a[:,:-1])&(a[:,1:]>=0)).any()
  assert not ((s[:,1:]==s[:,:-1])&(selected[:,1:]>=0)&(selected[:,1:]<=selected[:,:-1])).any()
  assert np.isin(selected[selected>=0],axis).all()
 if method=='molecule':assert valid.all()
 else:assert not valid[graph.members<2].any()
 return dict(positions=int(valid.sum()),complete=int(valid.all(1).sum()),empty=int((~valid.any(1)).sum()))
def combine(previous,part,k):
 if previous is None:return part
 assert previous.shape==part.shape and part.dtype==previous.dtype==np.uint64
 for i in range(0,len(part),2048):
  s=slice(i,i+2048)
  previous[s]=best(previous[s],part[s],k)
 return previous
def acquire(mode):
 stamped={};sources={}
 config=scope()
 for slot in range(1,S+1):
  note=load(job(slot));assert note['slot']==slot and note['source']==config
  assert note['region']==list(segments(slot))
  path=pin(artifact(slot,mode),note['data'][mode])
  assert path.stat().st_size==note['sizes'][mode]
  stamped[str(slot)]=sha(job(slot))
  sources[slot]=path
 return stamped,sources
def registered(mode):
 path=directory(mode)
 h=load(path/'receipt.json')
 assert h['source']['worker']==scope()and h['source']['merger']==sha(Path(__file__))
 assert h['source']['mode']==mode
 for k,v in h['source']['blocks'].items():pin(job(int(k)),v)
 return h,pin(path/'offers.npz',h['offers'])
def run(mode):
 t=time.monotonic();d=directory(mode);log=d/'receipt.json'
 if log.exists():
  registered(mode);print('verified',mode,sha(log));return
 parent=receipt()
 expected=scope()
 axis=read(pin(root()/'scales.npz',parent['scales']),'axis')['axis']
 assert axis.shape==(K,)and (np.diff(axis)>0).all()
 graph=groups()[mode];cache={};budget=depths(mode)
 blocks,files=acquire(mode)
 for slot,path in files.items():
  with np.load(path,allow_pickle=False)as z:
   assert set(z.files)==set(budget)
   for method,k in budget.items():
    v=z[method]
    assert v.shape==(len(graph.rows),k)and v.dtype==np.uint64
    cache[method]=combine(cache.get(method),v,k)
  print('merged',mode,slot,round(time.monotonic()-t,1),flush=True)
 final={'rows':graph.rows,'count':graph.members,'axis':axis};stats={}
 for method,k in budget.items():
  matrix=cache.pop(method)
  matrix.sort(axis=1)
  ids,score=unpack(matrix[:,::-1])
  stats[method]=merged(ids,score,axis,graph,mode,method)
  final[method]=ids;final[method+'_scores']=score
 dest=d/'offers.npz'
 save(dest,**final)
 seal=dict(worker=expected,blocks=blocks,merger=sha(Path(__file__)),mode=mode)
 text(log,dict(source=seal,coverage=stats,rows=len(graph.rows),offers=sha(dest),shape=budget,
   eligible=int((graph.members>=2).sum()),seconds=time.monotonic()-t,job=os.environ['PBS_JOBID']))
 print('committed',mode,sha(log),round(time.monotonic()-t,2))
def test():
 rng=np.random.default_rng(1809)
 n=91
 axis=np.arange(K,dtype='i4')
 for mode in ('mixed','forward_reassign'):
  graph=SimpleNamespace(rows=np.arange(n),members=rng.integers(0,13,size=n))
  for key,k in depths(mode).items():
   src=rng.integers(-100,100,(n,K),dtype='i2').astype('f')*.25
   if key!='molecule':
    src[graph.members<2]=FLOOR
    src[1:3,9:]=FLOOR
   prior=None
   for j in range(1,S+1):
    a,b=segments(j)
    current=best(np.empty((n,0),'u8'),packed(src[:,a:b],axis[a:b]),k)
    prior=combine(prior,current,k)
   ids,y=unpack(np.sort(prior,axis=1)[:,::-1]);merged(ids,y,axis,graph,mode,key)
   ref=np.argsort(-src,axis=1,kind='stable')[:,:k]
   val=np.take_along_axis(src,ref,axis=1)
   np.testing.assert_array_equal(y,val);np.testing.assert_array_equal(ids,np.where(y==FLOOR,-1,ref))
  print('verified',mode,n,K,len(depths(mode)))
if __name__=='__main__':
 from types import SimpleNamespace
 if not __debug__:raise RuntimeError('Require assertions')
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,choices=range(1,7));p.add_argument('--probe',action='store_true')
 opt=p.parse_args()
 if opt.probe:test()
 else:run(MODES[opt.slot-1])

