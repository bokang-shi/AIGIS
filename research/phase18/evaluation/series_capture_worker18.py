"""One of twelve recipient blocks. Exact associative top-k, resumable by signed output."""
from series_capture_io18 import *
import series_capture_core18 as capture
from series_capture_core18 import METHODS,BROAD,FLOOR
import argparse,sys,gc
GRAPH='ee7359b0523a7c7e08f34c69e2f257e4d82e73164eef92b02d80f8be29671d92'
MODES=('mixed','forward','disjoint','mixed_reassign','mixed_matched','forward_reassign')
def base(mode):return 'forward'if mode.startswith('forward')else'mixed'
def depths(mode):
 return {key:(184 if key in BROAD and mode==base(mode)else 24)for key in METHODS if key!='molecule'or mode==base(mode)}
def groups(local=False):
 h=roster(local)/'peers.json'
 spec=load(pin(h,GRAPH))
 data=read(pin(h.with_suffix('.npz'),spec['data']))
 ans={}
 for mode in MODES:
  z={k:data.get(mode+'_'+k)for k in ('rows','reps','peers','weights','cluster')}
  header=spec['checks'][mode]
  for k,text0 in zip(z,('subjects','members','graph','weights','exclusions'),strict=True):
   assert (None if z[k]is None else stamp(z[k]))==header[text0]
  g=capture.geometry(N,z['rows'],z['reps'],z['peers'],z['weights'],z['cluster'])
  assert g.knn.nnz==header['edges']and int((g.members>0).sum())==header['eligible']
  ans[mode]=g
 return ans
def packed(value,axis):
 # Unsigned, monotone encoding of float32. Higher scores and then
 # smaller reviewed accessions win. Zero key is never a valid target.
 assert axis.dtype.kind in 'iu'and axis.min()>=0 and axis.max()<20429
 assert value.dtype==np.float32 and np.isfinite(value).all()
 v=value.view('u4')
 order=np.where(value<0.,~v,v|np.uint32(0x80000000))
 return np.where(value>FLOOR,(order.astype('u8')<<16)|(65535-axis.astype('u8')),np.uint64(0))
def unpack(keys):
 mask=keys!=0
 ids=np.where(mask,65535-(keys&65535).astype('i4'),-1).astype('i2')
 v=(keys>>16).astype('u4')
 score=np.where(v>>31,v^np.uint32(0x80000000),~v).view('f')
 score[~mask]=FLOOR
 return ids,score
def best(a,b,k):
 merged=np.concatenate([a,b],axis=1)
 if merged.shape[1]<=k:return merged
 merged.partition(merged.shape[1]-k,axis=1)
 return merged[:,-k:].copy()
def accumulate(cache,mode,y,axis):
 n=len(y['peers'])
 for key,k in depths(mode).items():
  prev=cache.get(key)
  if prev is None:prev=np.empty((n,0),'u8')
  nxt=np.empty((n,min(k,prev.shape[1]+len(axis))),'u8')
  for start in range(0,n,2048):
   sl=slice(start,start+2048)
   nxt[sl]=best(prev[sl],packed(y[key][sl],axis),k)
  cache[key]=nxt
def ranked(raw,profile,axis,valid,stats,graphs,keep):
 focal,sign,evt=capture.raw(raw,profile,stats,valid)
 assert np.isfinite(focal).all()and evt.dtype==bool
 for mode,g in graphs.items():
  cnt,sub=capture.background(evt,g)
  field=capture.transfer(evt,g,cnt,sub)
  q=g.rows;y=capture.predictions(focal[q],sign[q],field)
  accumulate(keep[mode],mode,y,axis)
  del y,field,cnt,sub
def scope():
 return dict(generation=source_code(),raw=sha(root()/'source.json'),graph=GRAPH,
   method={k:sha(HERE/k)for k in ('series_capture_core18.py','series_capture_worker18.py','CAPTURE_SCORING.md')})
def job(slot):return root()/'blocks'/f'part{slot}.json'
def artifact(slot,mode):return scratch()/'candidates'/mode/f'part{slot}.npz'
def store_raw(path,obj):
 path.parent.mkdir(exist_ok=True,parents=True)
 tmp=path.with_suffix('.tmp.'+str(os.getpid()))
 with tmp.open('xb')as f:np.savez(f,**obj)
 h=sha(tmp);tmp.replace(path)
 return h
def worker(slot,width):
 t0=time.monotonic();source=scope()
 path=job(slot)
 if path.exists():
  old=load(path)
  assert old['source']==source and old['slot']==slot
  if all(artifact(slot,k).exists()and sha(artifact(slot,k))==old['data'][k]for k in MODES):
   print('verified',slot);return
 note,stats,data=fetch(slot)
 start,end=segments(slot)
 axes=stats['axis'];active=stats['degree']>0;prior=stats['prior']
 assert axes.shape==(K,)and active.sum()==note['linked']
 assert data.shape==(N,F,end-start)and stats['cut'].shape==(N,F,len(BUDGET))
 graphs=groups()
 cache={mode:{}for mode in graphs}
 print('ready',slot,start,end,round(time.monotonic()-t0,2),flush=True)
 for lo in range(0,end-start,width):
  hi=min(lo+width,end-start);ix=slice(start+lo,start+hi)
  ranked(data[:,:,lo:hi],prior[:,ix],axes[ix],active[ix],stats,graphs,cache)
  if lo==0 or hi==end-start or hi%(width*4)==0:
   print('position',slot,hi,end-start,round(time.monotonic()-t0,2),flush=True)
 del data;gc.collect()
 files={};sizes={}
 for mode in MODES:
  for k,v in cache[mode].items():
   assert v.shape==(len(graphs[mode].rows),depths(mode)[k])
  target=artifact(slot,mode);files[mode]=store_raw(target,cache.pop(mode))
  sizes[mode]=target.stat().st_size
 if path.exists():assert old['data']==files
 else:text(path,dict(source=source,slot=slot,width=width,region=[start,end],data=files,sizes=sizes,
   seconds=time.monotonic()-t0,job=os.environ['PBS_JOBID']))
 print('done',slot,sha(path),round(time.monotonic()-t0,2))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Checks required')
 opt=argparse.ArgumentParser();opt.add_argument('--slot',type=int,choices=range(1,S+1),required=True)
 opt.add_argument('--width',type=int,default=80,choices=range(24,129))
 args=opt.parse_args();worker(args.slot,args.width)

