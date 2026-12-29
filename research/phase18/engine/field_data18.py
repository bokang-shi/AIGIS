"""Load first-stage, expanded and training-only supervision arrays."""
from field_surface18 import *
from role_data18 import targets
from field_extract18 import EPOCHS,registered
from pathlib import Path
import json,hashlib
def inputs(require_complete=True):
 if LOCAL:
  # Generated data are loaded by their pinned hashes after the last extraction.
  pin=Path(__file__).with_name('field_sources18.json')
  if pin.is_file():return load(pin)
  if not require_complete:return {}
  raise FileNotFoundError(pin)
 return load(Path(__file__).with_name('field_sources18.json'))
def records(name,pins=None,partial=False):
 assert name in EPOCHS and SCOPE=='publication'
 if pins is None:pins=inputs(not partial)
 root=PRIVATE/'publication'
 mapping=registered();n=0
 for i in range(math.ceil(EPOCHS[name]/4096)):
  key='field_'+name+'_'+str(i)
  file=root/'journal'/(key+'.json')
  if partial and not file.is_file():break
  if not partial:assert sha(file)==pins[key]
  p=load(file);meta=p['meta']
  assert meta['guard']==GUARD and meta['source']==EARLY and meta['intervals']==INTERVALS and meta['axis']==str(axis()['axis_sha256'])
  [(f,digest)]=p['files'].items()
  raw=root/'results/metric/metric_overlap'/name/f'm{n:06d}.npz'
  old=mapping[raw.relative_to(PRIVATE).as_posix()]
  assert meta['receipt']==old
  a=signed_array(raw,old,['origin','features','ids'])
  b=signed_array(PRIVATE/f.replace(chr(92),'/'),digest,['origin','features','ids','columns'])
  assert tuple(b['columns'])==COLS and np.array_equal(a['origin'],b['origin'])
  assert np.all(b['ids']>=0)and np.all(np.diff(np.sort(b['ids'],axis=1),axis=1)>0)
  if name!='training':assert np.array_equal(b['origin'],np.arange(n,n+len(b['ids'])))
  yield a,b
  n+=len(b['origin'])
 if not partial:assert n==EPOCHS[name]
def annotations(origin):
 h=clean_history()
 q,t,y,keys,sign=targets(h,origin)
 raw=np.full(len(h['index']),-1,'i4');raw[origin]=np.arange(len(origin))
 which=raw[h['x']];exact=np.isfinite(h['px'])&(which>=0)
 named=which[exact].astype('i8')*20429+h['target'][exact]
 pos=np.searchsorted(keys,named).clip(max=len(keys)-1)
 good=keys[pos]==named
 weight=np.bincount(pos[good],weights=h['px'][exact][good],minlength=len(keys));counts=np.bincount(pos[good],minlength=len(keys))
 px=np.where(counts>0,(weight/counts.clip(1)-6.).clip(-3.,4.),np.nan).astype('f')
 assert np.isfinite(px).sum()>100000
 return keys,sign,px
def query_labels(x,ids,look):
 keys,sign,value=look
 key=x[:,None].astype('i8')*20429+ids
 loc=np.searchsorted(keys,key).clip(max=len(keys)-1);hit=keys[loc]==key
 truth=np.where(hit,sign[loc],-1).astype('i1');px=np.where(hit,value[loc],np.nan).astype('f2')
 assert np.logical_or(truth>=0,~np.isfinite(px)).all()
 return truth,px
def addresses(native,ids):
 n=ids.shape[0];u=match(native.long())[0]
 is_native=torch.arange(WIDTH,device=ids.device)[None]<(u>=0).sum(1)[:,None]
 assert torch.equal(ids[is_native].long(),u[u>=0])
 ix=(native[:,None]==ids[:,:,None,None]);value,idx=ix.to(torch.uint8).max(dim=-1)
 address=torch.where(value.bool(),idx,idx.new_full((),20)).to(torch.uint8)
 return address,is_native
def loadall(name,dev='cuda',probe=False):
 training=name=='training'
 n=EPOCHS[name]if not probe else min(EPOCHS[name],4096)
 bag={}
 def add(k,shape,dtype):
  bag[k]=torch.empty((n,*shape),device=dev,dtype=dtype)
 add('x',(WIDTH,len(COLS)),torch.float16)
 add('v',(3,20,25),torch.float16)
 add('index',(WIDTH,3),torch.uint8)
 add('base',(WIDTH,),torch.bool)
 add('ids',(WIDTH,),torch.int16)
 add('origin',(),torch.int32)
 if training:
  add('truth',(WIDTH,),torch.int8);add('px',(WIDTH,),torch.float16)
  reg=signed_array(PRIVATE/'publication/results/episodes/donors/reference.npz',REFERENCE,['origin'])['origin']
  labels=annotations(reg)
 i=0;tic=time.time()
 for a,b in records(name,partial=probe):
  last=i+len(b['origin']);sl=slice(i,last)
  if training:
   assert np.array_equal(b['origin'],reg[sl])
   truth,px=query_labels(np.arange(i,last),b['ids'],labels)
   bag['truth'][sl]=torch.as_tensor(truth,device=dev)
   bag['px'][sl]=torch.as_tensor(px,device=dev)
  for k,u in [('x',b['features']),('v',a['features']),('ids',b['ids']),('origin',b['origin'])]:bag[k][sl]=torch.as_tensor(u,device=dev)
  for j in range(i,last,768):
   p=slice(j,min(j+768,last))
   native=torch.as_tensor(a['ids'][j-i:j-i+p.stop-j],device=dev)
   bag['index'][p],bag['base'][p]=addresses(native,bag['ids'][p])
  i=last
  if probe:break
 assert i==n
 assert bag['base'][:,0].all()
 if training:
  t=bag['truth'];old=bag['base'];stamp('field train',n,'primary A/W',int(((t==1)&old).sum()),int(((t==0)&old).sum()),
    'extra A/W',int(((t==1)&~old).sum()),int(((t==0)&~old).sum()))
 stamp('read',name,n,round(time.time()-tic,2))
 return bag
def feats(d,ix):return tuple(d[k][ix]for k in ('x','v','index','base'))
