"""Independent complementary proposal and physical evidence address cache.

All chemistry arms nominate without inspecting the frozen 72-position
slate. The pooled address table gives coordinate lookup only.
Outcome labels are neither read nor stored here.
"""
from spatial_search18 import *
BASEFILE=(RUN/'inputs/fixed'if ON_CX3 else OUT/'breadth/concordance')/'ligand_projection.npz'
ADDRESS_PIN='e0867f0ad36ee808780888d12474496572fc07c7deb2ecdb944d88f04da6ef0a'
PRIMARY=99
EXTRA=36
WIDTH=PRIMARY+EXTRA
MERGE=FULL/'candidate_addresses.npz'
TRACE=REPORT/'spatial_attach.json'
VALUES=CACHE/'mapped.npy'
def checked(key,stamp):
 packet,storage,compact=artifacts(key)
 file=REPORT/f'spatial_search_{key}.json'
 rec=json.loads(file.read_text());c=rec['config']
 assert rec['signature']==hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
 assert c['candidate']==key and c['source']==stamp and c['training']==PIN and c['worker']==sha(HERE/'spatial_search18.py')
 assert c['compiled']['source']==sha(LIB)and c['columns']==list(NAMES)and c['context']==list(CUES)
 assert rec['held_labels']==0 and rec['original_only']and rec['matrix']==sha(storage)
 assert rec['files'][packet.name]==sha(packet)
 x=np.load(storage,mmap_mode='r')
 assert x.shape==tuple(rec['shape'])
 z=read(packet,'query','support','receivers','top','eligible','context')
 assert z['top'].shape==(len(z['query']),len(STRATEGIES),DEPTH)
 assert x.shape==(len(z['query']),len(z['receivers']),len(NAMES))and x.dtype==np.float16
 assert np.all(np.diff(z['receivers'])>0)and np.all(z['support']>0)
 return z,x,sha(file)
def proposals(arms,eligible):
 total=len(arms[0]);results=np.empty((total,EXTRA),'i2')
 # Equal contribution from actual structure, matched controls and graph.
 # The four preference profiles have the same reciprocal-rank schedule.
 w=(3./(2.+np.arange(1,DEPTH+1))).astype('d')
 for start in range(0,total,160):
  sl=slice(start,start+160)
  count=len(arms[0][sl])
  stack=np.stack([a[sl]for a in arms],axis=1)
  rows=np.arange(count,dtype='i8')[:,None,None,None]
  code=(rows*TGT+stack).ravel()
  ballots=np.broadcast_to(w,stack.shape).ravel()
  v=np.bincount(code,weights=ballots,minlength=count*TGT).reshape(count,TGT)
  # Equal scores break on stable protein index.
  order=np.argsort(-np.round(v,12),axis=1,kind='stable')[:,:EXTRA]
  assert (take(v,order)>0.).all()
  results[sl]=order
 validate(results,eligible)
 return results
def channel(receivers):
 x=np.full(2*TGT+1,-1,'i4')
 x[receivers]=np.arange(len(receivers))
 return x
def project(ids,lookup,x):
 assert len(ids)==len(x)
 out=np.zeros((*ids.shape,2,len(NAMES)),'f2')
 for level in (0,1):
  ix=np.where(ids>=0,lookup[ids+TGT*level],-1)
  rows,col=np.where(ix>=0)
  out[rows,col,level]=x[rows,ix[rows,col]]
 return out
def stitch(views,frames,packed,eligible):
 first=frames[0]
 query=first['query']
 assert np.diff(query).min()>0 and query[0]>=0 and query[-1]<len(packed)
 assert packed.shape==(len(packed),PRIMARY)
 for z in frames:
  for key in ('query','support','receivers','eligible'):np.testing.assert_array_equal(z[key],first[key])
 np.testing.assert_array_equal(first['eligible'],eligible)
 choices=proposals([item['top']for item in frames],eligible)
 supplement=np.full((len(packed),EXTRA),-1,'i2');supplement[query]=choices
 support=np.zeros(2*TGT,'i4')
 support[first['receivers']]=first['support']
 context=np.zeros((len(packed),len(KEYS),len(CUES)),'f')
 context[query]=np.stack([v['context']for v in frames],axis=1)
 lookup=channel(first['receivers'])
 carrier=np.column_stack((packed,supplement))
 path=VALUES.with_suffix('.new.npy')
 path.parent.mkdir(exist_ok=True,parents=True)
 shape=(*carrier.shape,len(KEYS),2,len(NAMES))
 blob=np.lib.format.open_memmap(path,mode='w+',dtype='f2',shape=shape)
 present=np.zeros(len(packed),bool);present[query]=True
 for i in range(0,len(views)):
  for start in range(0,len(query),512):
   s=slice(start,min(start+512,len(query)))
   q=query[s]
   blob[q,:,i]=project(carrier[q],lookup,views[i][s])
  blob[~present,:,i]=0.
  test=np.array([0,2,len(query)-1,2])
  loc=query[test]
  check=project(carrier[loc,::-1],lookup,views[i][test])
  np.testing.assert_array_equal(check,blob[loc,:,i][:,::-1])
  for r in [0,1]:
   for t in range(2):
    for col in (2,5,90,99,130):
     target=carrier[loc[r],col]
     index=lookup[target+t*TGT]if target>=0 else -1
     expected=views[i][test[r],index]if index>=0 else np.zeros(len(NAMES),'f2')
     np.testing.assert_array_equal(expected,blob[loc[r],col,i,t])
 assert not blob[~present].any()
 blob.flush()
 del blob;path.replace(VALUES)
 return dict(extra=supplement,support=support.reshape(2,TGT).T.copy(),context=context,present=present),shape
def rig():
 x=read(BASEFILE,'eligible','packed','reverse')
 assert sha(BASEFILE)==ADDRESS_PIN and x['eligible'].sum()==2117
 validate(x['packed'],x['eligible'],pad=True)
 return x
def attach():
 assert ON_CX3
 t=time.time();base=rig()
 z,stamp=verify_basis()
 raw=[checked(k,stamp)for k in KEYS]
 frames,values,pins=zip(*raw)
 log('sealed geometry views validated',len(values))
 meta,shape=stitch(values,frames,base['packed'],base['eligible'])
 q=z['ids'][z['ids']>=H]-H
 np.testing.assert_array_equal(np.flatnonzero(meta['present']),q)
 cue=np.zeros((N,7),'f')
 live=z['ids']>=H
 cue[q,:2]=np.column_stack((z['count'][live],z['atoms'][live]))
 cue[q,2:]=z['summary'][live]
 assert np.isfinite(cue).all()
 address=compressed(MERGE,**meta,physical=cue,keys=np.asarray(KEYS),receiver_fields=np.asarray(NAMES))
 receipt=dict(code=sha(Path(__file__)),base=ADDRESS_PIN,search=list(pins),bank=stamp,shape=list(shape),
   matrix=sha(VALUES),roles=KEYS,valid=int(len(q)),new=EXTRA)
 done('spatial_attach',[address],configuration=receipt,labels=0,seconds=time.time()-t)
 log('coordinates sealed',shape,sha(address))
def fixture_attach():
 assert not ON_CX3
 n=282;rng=np.random.default_rng(151)
 mask=rig()['eligible']
 perm=rng.choice(np.flatnonzero(mask),size=470,replace=False)
 def top():
  return np.stack([rng.choice(perm,size=DEPTH,replace=False)for i in range(n*len(STRATEGIES))]).reshape(n,len(STRATEGIES),DEPTH)
 q=np.arange(n);keys=np.sort(np.r_[perm[:221],perm[9:300]+TGT]).astype('i4')
 frames=[dict(eligible=mask,receivers=keys,support=np.arange(len(keys))+1,query=q,top=top(),context=rng.random((n,len(CUES))))for _ in KEYS]
 values=[rng.random((n,len(keys),len(NAMES)),dtype='f').astype('f2')for _ in KEYS]
 packed=rig()['packed'][:n+8]
 x,shape=stitch(values,frames,packed,mask)
 test=proposals([v['top'][::-1]for v in frames[::-1]],mask)
 np.testing.assert_array_equal(test,x['extra'][:n][::-1])
 assert (x['extra'][n:]<0).all()
 # Recompute after shuffling all lookup-only addresses.
 y,_=stitch(values,frames,packed[:,::-1],mask)
 np.testing.assert_array_equal(x['extra'],y['extra'])
 print('verified shape proposals',shape)
if __name__=='__main__':fixture_attach()if '--fixture'in sys.argv else attach()
