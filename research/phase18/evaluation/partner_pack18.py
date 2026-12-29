"""Compile consensus alternatives without test labels and verify replay."""
from partner_read18 import *
from partner_consensus18 import distributions,proposals
STREAMS=('consensus','corroboration','distinct','prior','linked','fixed','high','primary')
def defaults(name,bank):
 r=sm.read(DATE/f'reference/{name}.npz','selection_count','fit_sha256')
 p=sm.read(DATE/f'presence/{name}.npz','full','coverage','fit_sha256')
 meta=sm.load(OUT/name/'ready.json')['proof']
 assert str(p['fit_sha256'])==str(r['fit_sha256'])==SOURCES[name]
 assert sm.sha(DATE/f'presence/{name}.npz')==meta['presence'] and sm.sha(DATE/f'reference/{name}.npz')==meta['reference']
 return distributions(bank,r['selection_count'],p['full'],p['coverage'])
def annotation(name,variants=STREAMS):
 z,ids,v,slate,proof=source(name)
 y,m=defaults(name,z)
 n=len(ids)
 original=proposals(z,y,m,ids,v,variants)
 a=np.random.default_rng(471814).permutation(n)[:799]
 index=np.r_[0,0,2,n-1,a]
 for key,val in proposals(z,y,m,ids[index],v[index],variants).items():
  sm.same(val,original[key][index])
 for k in variants:
  p=original[k+'_ids']
  assert p.shape==(n,16)and p.min()>=0 and p.max()<N
  assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()and not z.direct[p].any()
  assert np.isfinite(original[k+'_score']).all()
  marker('projected',k)
 return original,proof,slate
def emit(name):
 dest=OUT/name/'consensus.npz'
 meta=dest.with_suffix('.json')
 if meta.exists():
  info=sm.load(meta)
  assert info['code']==sm.sha(H/'partner_pack18.py') and info['source']==sm.sha(H/'partner_consensus18.py')
  assert info['result']==sm.sha(dest);return
 result,proof,z=annotation(name)
 compact={}
 for key,a in result.items():
  if key.endswith('_fields'):continue
  compact[key]=a
 sm.save(dest,**compact,query_origin=z['query_origin'],source_sha=z['source_sha'],axis_sha256=sm.AXIS)
 sm.dump(meta,dict(code=sm.sha(H/'partner_pack18.py'),source=sm.sha(H/'partner_consensus18.py'),result=sm.sha(dest),
     manifest=proof,hashes={k:sm.stamp(v)for k,v in compact.items()}))
 marker('saved',dest,dest.stat().st_size)
def load_consensus(s,proof):
 path=OUT/s.name/'consensus.npz'
 m=sm.load(path.with_suffix('.json'))
 assert sm.sha(path)==m['result']and m['manifest']==proof
 assert m['code']==sm.sha(H/'partner_pack18.py')and m['source']==sm.sha(H/'partner_consensus18.py')
 z=sm.read(path)
 sm.same(z.pop('query_origin'),s.back)
 assert str(z.pop('axis_sha256'))==sm.AXIS and str(z.pop('source_sha'))==s.source
 assert {k:sm.stamp(v)for k,v in z.items()}==m['hashes']
 return z
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('name',choices=tuple(SOURCES))
 emit(ap.parse_args().name)
