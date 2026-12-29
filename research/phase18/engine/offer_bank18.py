"""Combine signed broad evidence with out-of-fold neural retrieval at training.

Reference and actual panel predictions take the same path. All historical
indices map back to the exact first-stage ID and query in the reference bank.
"""
from field_data18 import *
from metric_network18 import gather
LIMIT=112;OLD=64
PARTITION='edc0139184e9fb63d5fe1adc2566b4d2897b7031c2903ee6d0216889ff5e801d'
NEW='offer_slate_coupled_aligned_tail_'
EXTENDED='offer_extended_'
CHANNELS=tuple(k+'_'+str(e)+'_'+s for k in ('coupled','aligned','tail')for e in (6,15)for s in ('logobs','sign','strength'))+('teacher_count',)
def source_pins():
 return load(Path(__file__).with_name('offer_sources18.json'))
def get(key,pins,*cols):
 j=PRIVATE/'publication/journal'/(key+'.json')
 assert sha(j)==pins[key]
 z=load(j)
 [(f,digest)]=[(p,d)for p,d in z['files'].items()if p.endswith('.npz')]
 data=signed_array(PRIVATE/f.replace(chr(92),'/'),digest,list(cols))
 return data,z,digest
def batches(name,probe=False):
 assert name in EPOCHS
 pins=source_pins()
 r,_,d=get('offer_folds',pins,'fold','allowed','origin')
 assert d==PARTITION
 keys=('index','ids','origin','features','columns')
 for i in (range(8)if name=='training'else [8]):
  label=name+'_'+str(i)
  t,k,s=get(NEW+label,pins,*keys)
  a,h,p=get(EXTENDED+label,pins,*keys)
  assert h['source']==s and k['partition']==PARTITION and h['guard']==GUARD
  assert tuple(t['columns'])==CHANNELS and tuple(a['columns'])==COLS
  assert np.array_equal(t['origin'],a['origin'])and np.array_equal(t['index'],a['index'])
  assert np.array_equal(t['ids'][:,OLD:],a['ids'])and np.all(t['ids']>=0)
  assert np.diff(np.sort(t['ids'],axis=1),axis=1).min()>0
  if name=='training':
   ix=np.flatnonzero(r['fold']==i)
   assert np.array_equal(t['index'],ix)and np.array_equal(t['origin'],r['origin'][ix])
   assert not r['allowed'][i,t['origin']].any()
  else:assert np.array_equal(t['index'],t['origin'])and np.array_equal(t['origin'],np.arange(EPOCHS[name]))
  yield t,a
  if probe:break
def data(name,dev,probe=False):
 tic=time.time()
 train=name=='training'
 n=EPOCHS[name];out={};u=np.arange(n)
 if train and probe:
  r=get('offer_folds',source_pins(),'fold')[0];u=np.flatnonzero(r['fold']==0)
 address=np.full(n,-1,'i4');address[u]=np.arange(len(u))
 cols=len(u)
 def allocate(k,*shape,dtype=torch.float16):
  out[k]=torch.empty((cols,*shape),dtype=dtype,device=dev)
 allocate('x',LIMIT,len(COLS));allocate('u',LIMIT,len(CHANNELS));allocate('v',3,20,25)
 allocate('address',OLD,3,dtype=torch.uint8);allocate('direct',OLD,dtype=torch.bool)
 allocate('ids',LIMIT,dtype=torch.int16);allocate('origin',dtype=torch.int32)
 if train:
  allocate('truth',LIMIT,dtype=torch.int8);allocate('amount',LIMIT)
  reg=signed_array(PRIVATE/'publication/results/episodes/donors/reference.npz',REFERENCE,['origin'])['origin']
  lab=annotations(reg)
 coverage=np.zeros(cols,'i1')
 def asindex(a):return torch.as_tensor(a,dtype=torch.int64,device=dev)
 for t,a in batches(name,probe):
  for k in range(0,len(t['index']),1536):
   s=slice(k,k+1536);loc=t['index'][s];index=asindex(address[loc]);coverage[address[loc]]+=1
   assert np.all(address[loc]>=0)
   ids=t['ids'][s]
   for key0,v in [('ids',ids),('u',t['features'][s]),('origin',t['origin'][s])]:
    dest=out[key0];dest[index]=torch.as_tensor(v,device=dev,dtype=dest.dtype)
   out['x'][index,OLD:]=torch.as_tensor(a['features'][s],device=dev)
   if train:
    assert np.array_equal(reg[loc],t['origin'][s])
    truth,amount=query_labels(loc,ids,lab)
    out['truth'][index]=torch.as_tensor(truth,device=dev)
    out['amount'][index]=torch.as_tensor(amount,device=dev)
 del t,a
 assert (coverage==1).all()
 offset=0
 for a,b in records(name):
  choice=address[offset:offset+len(b['ids'])]
  for k in range(0,len(choice),768):
   sl=slice(k,k+768);rows=choice[sl];sel=rows>=0
   if not sel.any():continue
   index=asindex(rows[sel])
   ids=torch.as_tensor(b['ids'][sl][sel],device=dev)
   assert torch.equal(out['ids'][index,:OLD],ids)
   assert torch.equal(out['origin'][index].long(),asindex(b['origin'][sl][sel]))
   out['x'][index,:OLD]=torch.as_tensor(b['features'][sl][sel],device=dev)
   out['v'][index]=torch.as_tensor(a['features'][sl][sel],device=dev).half()
   old=torch.as_tensor(a['ids'][sl][sel],device=dev)
   out['address'][index],out['direct'][index]=addresses(old,ids)
   coverage[rows[sel]]+=1
  offset+=len(b['ids'])
 assert (coverage==2).all()and offset==n
 if train:
  for sign in (1,0):
   mask=out['truth']==sign
   stamp('regions',sign,'counts',int((mask[:,:OLD]&out['direct']).sum()),int((mask[:,:OLD]&~out['direct']).sum()),int(mask[:,OLD:].sum()))
 stamp('loaded',name,cols,round(time.time()-tic,3))
 return out
def pack(x,ix):return tuple(x[k][ix]for k in ('x','u','v','address','direct'))
