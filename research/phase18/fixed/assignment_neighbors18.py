"""Exact chemistry-matched alternative identities for a reporting study.

The search only concerns historical receptor assignments. No development
report, assay sign or query structure enters the matching kernel. Repeated
chemical aliases provide one reference row. Each row is excluded from its
own nearest-neighbour lists before receptor-specific choices are made.
"""
from bench import *
from series_paths18 import digest,compressed
import project_binary18 as search
import project_panel18 as p
import gc
CACHE=(Path(os.environ['SCR'])/'fixed'if ON_CX3 else OUT/'assignment/test')/'assignment'
DIR=OUT/'assignment';MODEL=MODELS/'assignment'
PARTS=4
DEPTH=80
def receipt(slot):return REPORT/f'assignment_neighbors_{slot}.json'
def packet(slot):return MODEL/f'historical_{slot}.npz'
def signature(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def roster():
 data,registered=p.verified()
 index,reps,fp=search.register()
 same=reps[data['mol']]
 assert same.max()<len(fp)
 for i in range(0,len(index),4096):
  sl=slice(i,i+4096);np.testing.assert_array_equal(fp[index[sl]],fp[same[sl]])
 groups=np.flatnonzero(data['multiplicity']>0).astype('i4')
 assert len(groups)==447419 and np.all(np.diff(groups)>0)
 return data,groups,np.ascontiguousarray(fp[index[groups]]),sha(p.NOTE)
def strip(ids,values,alias):
 keep=ids!=alias[:,None,None]
 assert np.all(keep.sum(-1)>=DEPTH)
 keep&=np.cumsum(keep,axis=2)<=DEPTH
 shape=(len(alias),len(search.MODES),DEPTH)
 x=ids[keep].reshape(shape);v=values[keep].reshape(shape)
 assert np.all(np.diff(v,axis=-1)<=0)and np.all(np.diff(np.sort(x,axis=-1),axis=-1)>0)
 assert not np.any(x==alias[:,None,None])
 return x,v
def compute(slot):
 assert ON_CX3 and 0<=slot<PARTS
 started=time.time();search.native.probe()
 data,gallery,d,pin=roster();del data;gc.collect()
 index=np.array_split(np.arange(len(gallery),dtype='i4'),PARTS)[slot]
 cfg=dict(role=p.ROLE,source=sha(Path(__file__)),base=sha(HERE/'project_binary18.py'),search=sha(HERE/'series_search18.py'),
    native=search.native.native()[1],gallery=digest(gallery),queries=digest(gallery[index]),slot=slot,
    parts=PARTS,width=DEPTH,roster=pin,views=search.MODES,labels=0,external_molecules=0,reference=p.PINS['reference'])
 key=signature(cfg)
 cache=CACHE/'matches'/key[:18];cache.mkdir(exist_ok=True,parents=True)
 raw,score=search.blocks(d[index],d,gallery,DEPTH+1,key,cache)
 x,v=strip(raw,score,gallery[index])
 assert x.shape==(len(index),2,DEPTH)
 output=compressed(packet(slot),query=gallery[index],neighbors=x,similarity=v.astype('f2'))
 feature=dict(queries=len(index),median_top=np.median(v[:,:,0],axis=0).tolist(),median_tail=np.median(v[:,:,-1],axis=0).tolist(),
       min_top=np.min(v[:,:,0],axis=0).tolist(),overlap=float((x[:,0,0]==x[:,1,0]).mean()))
 done(receipt(slot).stem,[output],signature=key,configuration=cfg,summary=feature,seconds=time.time()-started)
 log('verified alternative gallery',feature)
def recover(gallery):
 ids=[];sim=[];pins=[]
 for slot,index in enumerate(np.array_split(np.arange(len(gallery)),PARTS)):
  note=receipt(slot);rec=json.loads(note.read_text());cfg=rec['configuration']
  assert signature(cfg)==rec['signature']and cfg['slot']==slot and cfg['parts']==PARTS and cfg['width']==DEPTH
  assert cfg['source']==sha(HERE/'assignment_neighbors18.py')and cfg['base']==sha(HERE/'project_binary18.py')
  assert cfg['search']==sha(HERE/'series_search18.py')and cfg['roster']==sha(p.NOTE)
  assert cfg['labels']==0 and cfg['external_molecules']==0 and cfg['gallery']==digest(gallery)
  f=packet(slot);assert sha(f)==rec['files'][f.name]
  z=read(f);np.testing.assert_array_equal(z['query'],gallery[index])
  n=z['neighbors'];assert n.shape==(len(index),2,DEPTH)
  assert not np.any(n==gallery[index,None,None])and np.all(np.diff(z['similarity'],axis=-1)<=0)
  ids.append(n);sim.append(z['similarity']);pins.append(sha(note))
 return np.concatenate(ids),np.concatenate(sim),pins
def fixture():
 assert not ON_CX3
 source=np.load(p.MEASURED,mmap_mode='r')
 idx=read(p.WIDE,'broad_index')['broad_index'][:3508];d=source[idx];gallery=idx.astype('i4')
 part=np.linspace(2,len(d)-2,21).astype('i4')
 search.native.scalar_binary(d[part[:7]],d,DEPTH+1)
 i,val=search.blocks(d[part],d,gallery,DEPTH+1,'check')
 a,b=strip(i,val,gallery[part])
 print('paired exact C/P23 donor exclusion',a.shape,b[:,0,0].mean())
if __name__=='__main__':fixture()if '--fixture'in sys.argv else compute(SLOT-1)
