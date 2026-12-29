"""Frozen five-view comparison, identical C/P23 donors and historical probe.

The earlier benchmark's exact five-view Dice overlap is evaluated on both
galleries. We retain the straight mean and radius-two-focused formulations.
"""
from bench import *
import project_panel18 as source
from motif_features18 import STRUCTURE,STRUCT_SHA
from series_paths18 import digest,compressed
import series_search18 as native
MODES=('mean','focused')
K=128;PROBE=32
RESULT=source.OUTPUT/'raw_chemical.npz'
LOG=REPORT/'project_binary.json'
def register():
 assert sha(source.WIDE)==source.WIDE_SHA and sha(STRUCTURE)==STRUCT_SHA
 assert sha(source.MOLECULES)==source.PINS[source.MOLECULES.name]and sha(source.MEASURED)==source.PINS['reference']
 x=read(source.WIDE,'broad_index','identity_group')
 group=x['identity_group']
 first=np.full(source.N_ID,len(group),'i4')
 np.minimum.at(first,group,np.arange(len(group)))
 np.testing.assert_array_equal(group[first],np.arange(source.N_ID))
 return x['broad_index'][first],read(STRUCTURE,'representatives')['representatives'],np.load(source.MEASURED,mmap_mode='r')
def totals(z):
 h=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 out=np.empty(z.shape[:2],'u2')
 for i in range(0,len(z),8192):out[i:i+8192]=h[z[i:i+8192]].sum(2,dtype='u2')
 return out
def blocks(query,d,bank,k,key,sandbox=None):
 start=time.time()
 result=np.empty((len(query),2,k),'i4');strength=np.empty_like(result,dtype='f')
 qsize=totals(query);size=totals(d)
 for i in range(0,len(query),1536):
  sl=slice(i,min(len(query),i+1536))
  f=sandbox/f'{i:06d}.npz'if sandbox is not None else None
  card=f.with_suffix('.json')if f else None
  state=json.loads(card.read_text())if card and card.is_file()and f.is_file()else{}
  stamp=dict(block=i,signature=key,query=digest(query[sl]),gallery=digest(bank))
  if state.get('stamp')==stamp and sha(f)==state['sha']:
   x=read(f);j=x['index'];v=x['score']
  else:
   j,v=native.binary(query[sl],d,qsize[sl],size,k)
   if f:
    put(f,index=j,score=v)
    jwrite(card,dict(stamp=stamp,sha=sha(f)))
  assert (j>=0).all()and (j<len(bank)).all()and np.all((v>=0)&(v<=1.000001))
  result[sl]=bank[j];strength[sl]=v
  log('matched gallery search',sl.stop,len(query),len(d),round(time.time()-start,1))
 assert np.all(np.diff(np.sort(result,axis=-1),axis=-1)>0)and np.all(np.diff(strength,axis=-1)<=0.)
 sample=np.asarray([0,len(query)-1,8,0,3])
 j,v=native.binary(np.ascontiguousarray(query[sample]),d,qsize[sample],size,k)
 np.testing.assert_array_equal(result[sample],bank[j]);np.testing.assert_array_equal(strength[sample],v)
 return result,strength
def main():
 assert ON_CX3
 start=time.time();native.probe()
 data,receipt=source.verified();index,representatives,reference=register()
 prototype=representatives[data['mol']]
 assert prototype.max()<len(reference)
 for i in range(0,len(index),4096):
  sl=slice(i,i+4096);np.testing.assert_array_equal(reference[index[sl]],reference[prototype[sl]])
 candidate=np.flatnonzero(data['multiplicity']>0).astype('i4')
 gallery=np.flatnonzero((data['doc_of']>=0)&~data['hold']).astype('i4')
 held=np.flatnonzero(data['hold']).astype('i4')
 assert not np.intersect1d(gallery,held).size and len(candidate)==447419 and len(gallery)==386913
 query=read(source.MOLECULES,'fp')['fp'];assert query.shape==(N,5,256)
 cfg=dict(roster=sha(source.NOTE),source=sha(Path(__file__)),native=sha(HERE/'series_search18.py'),kernel=native.native()[1],
   role=source.ROLE,labels=0,benchmarks=MODES,prototype=digest(prototype),gallery=digest(candidate),probe=digest(gallery))
 key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 work=source.CACHE/'binary'/key[:20];(work/'probe').mkdir(parents=True,exist_ok=True)
 ids,val=blocks(query,reference[index[candidate]],candidate,K,key,work)
 nearest,v=blocks(reference[index[held]],reference[index[gallery]],gallery,PROBE,key,work/'probe')
 assert not np.isin(nearest,held).any()
 doc=data['doc_of'];test=doc[held]
 possible=np.isin(test,doc[gallery]);m=doc[nearest]==test[:,None,None]
 compressed(RESULT,ids=ids,similarity=val,history=held,doc=test,available=possible,matched=m,probe_peers=nearest,probe_scores=v)
 done(LOG.stem,[RESULT],signature=key,configuration=cfg,gallery=len(candidate),eligible_history=len(gallery),seconds=time.time()-start,
    primary=float(m[possible,0,0].mean()),focused=float(m[possible,1,0].mean()))
 log('verified identical training-only and peer galleries',len(candidate),len(gallery))
def fixture():
 assert not ON_CX3
 a,rep,h=register()
 index=read(source.MAPPING,'index')['index'];prototype=rep[index[a]]
 assert prototype.max()<len(h)
 for i in range(0,len(a),8192):
  sl=slice(i,i+8192);np.testing.assert_array_equal(h[a[sl]],h[prototype[sl]])
 q=read(source.MOLECULES,'fp')['fp'][:19].copy()
 bb=np.arange(3000,dtype='i4')
 cover=h[a[bb]]
 native.scalar_binary(q,cover,16)
 ids,v=blocks(q,cover,bb,16,'fixture')
 assert ids.shape==(19,2,16)
 print('verified unique historical profile coverage, Dice arithmetic, repeated and reversed lookups')
if __name__=='__main__':fixture()if '--fixture'in sys.argv else main()
