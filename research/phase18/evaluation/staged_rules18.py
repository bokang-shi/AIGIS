"""Check every decision against its dated source slate before evaluating outcomes."""
from staged_inputs18 import *
import score18 as sc
import argparse
FIX=('direct_only','receiver','preserve_full_high_both','cap3','tail3')
TEST='chosen'
BASELINES=FIX+(TEST,)
CHEM=tuple('chemical_'+k for k in ('sharp','conservative','association','overlap','combined'))
UNION=('direct_union','direct_weak','union_chosen','union_protected','union_priority','union_reach',
        'union_tail3','union_tail1','direct_union_same_seats','chemical_sharp_same_seats','chemical_tail3')
MAIN=BASELINES+CHEM+UNION
FIXED_LARGE=FIX+CHEM
ALT=('protected','open_gate','weak_guard','priority','reach','discovery','reorder')
# head, transfer cap, reranking. Independent implementation of admissible membership.
RULES=dict(chosen=(2,3,False),protected=(3,2,False),open_gate=(0,10,False),
 weak_guard=(1,4,False),priority=(1,4,False),reach=(1,6,False),
 discovery=(0,7,False),reorder=(1,4,True))

def verify_rules(ids,order,direct):
 n=len(ids)
 assert ids.ndim==2 and ids.shape[1]>=20 and ids.shape[1]%2==0
 ids=sc._top(ids,n,AXIS)
 width=ids.shape[1]//2
 D=ids[:,:width];T=ids[:,width:]
 assert direct[D].all()and not direct[T].any()
 for k,z in order.items():
  assert sc._top(z,n,AXIS).shape==(n,10)
 assert np.array_equal(order['direct_only'],D[:,:10])
 assert np.array_equal(order['tail3'],np.column_stack((D[:,:7],T[:,:3])))
 guard=order['preserve_full_high_both']
 base=order['receiver'];known=direct[guard]
 assert np.array_equal(known,direct[base]) and np.array_equal(base[known],guard[known])
 seen=np.cumsum(~known,axis=1)
 transfer=(~known)&(seen<=3)
 dpos=np.cumsum(~transfer,axis=1)-1
 cap=np.where(transfer,guard,np.take_along_axis(D,dpos,axis=1))
 assert np.array_equal(cap,order['cap3'])
 for k,(h,c,rerank) in RULES.items():
  if k not in order:continue
  z=order[k];d=direct[z]
  assert d[:,:h].all() and (np.count_nonzero(~d,axis=1)<=c).all(),k
  if rerank:
   assert np.any(z[:,:,None]==ids[:,None,:],axis=2).all()
   continue
  ii=np.where(d,d.cumsum(1)-1,(~d).cumsum(1)+width-1)
  assert np.array_equal(z,np.take_along_axis(ids,ii,axis=1)),k
def role_checks(s,z,meta,ids):
 """Revalidate source digests and membership without importing rank- or model-fitting code."""
 name=s.name;active=name!='offaxis_bdb'
 path=PUB/'results/staged'
 assert meta['trained_policies']==active
 assert meta['folds']==sha(PUB/'results/admission/folds_v2.npz')
 assert meta['seats']==sha(PUB/f'journal/seats_{name}.json')
 src=meta['source']
 assert src==dict(panel=name,axis=FULL,source=s.source,bank=s.details['fit'],fit=s.details['fit_sha'])
 expected=s.fold if name in HELD else np.full(s.n,5,'i4')
 assert np.array_equal(z['fold'],expected)
 for key,digest in meta['files'].items():
  relative=Path(key.replace('\\','/'))
  assert relative.parts[0]=='publication'and '..'not in relative.parts
  assert sha(BASE/relative)==digest
 for key in CHEM:assert s.direct[z[key]].all()
 if not active:
  assert not meta['trained'] and not meta['policies']
  assert not set(UNION+ALT+(TEST,))&set(z)
 else:
  assert set(meta['trained'])=={f'{side}_{i}'for side in range(3)for i in np.unique(expected)}
  for key,digest in meta['trained'].items():
   side,i=map(int,key.split('_'));card=PUB/'models/seats'/('direct','held','union')[side]/('all'if i==5 else 'minus'+str(i))/'model.json'
   assert sha(card)==digest
   data=json.loads(card.read_text('utf8'))
   assert data['spec']['side']==side and data['spec']['fold']==i
   for f,v in data['files'].items():assert sha(card.parent/f)==v
  pred=load(path/(name+'_confidence.npz'),'ids','union_ids','query_origin','fold','fields')
  assert np.array_equal(pred['query_origin'],s.back)and np.array_equal(pred['fold'],expected)
  assert pred['fields'].tolist()==['reported','conditional','recovered']
  assert np.array_equal(pred['ids'].reshape(s.n,-1),ids)
  assert np.array_equal(pred['ids'][:,1],pred['union_ids'][:,1])
  union=pred['union_ids'][:,0]
  sc._top(union,s.n,AXIS)
  assert s.direct[union].all()and np.array_equal(union[:,:10],z['direct_union'])
  for k,(h,c,r) in RULES.items():
   assert meta['policies'][k]['head']==h and meta['policies'][k]['cap']==c and bool(meta['policies'][k]['rerank'])==r
   if r:continue
   v=sc._top(z['union_'+k],s.n,AXIS)
   known=s.direct[v]
   assert known[:,:h].all()and np.all((~known).sum(1)<=c)
   pos=np.where(known,known.cumsum(1)-1,(~known).cumsum(1)+union.shape[1]-1)
   assert np.array_equal(v,np.take_along_axis(pred['union_ids'].reshape(s.n,-1),pos,axis=1))
  for k in ('direct_union','chemical_sharp'):
   y=z['chosen'];u=s.direct[y];seq=np.take_along_axis(z[k],np.maximum(0,u.cumsum(1)-1),1)
   assert np.array_equal(z[k+'_same_seats'],np.where(u,seq,y))
  for new,src,k in [('union_tail3','direct_union',3),('union_tail1','direct_union',1),('chemical_tail3','chemical_sharp',3)]:
   assert np.array_equal(z[new],np.column_stack((z[src][:,:10-k],ids[:,12:12+k])))
  assert s.direct[z['direct_weak']].all()
 chem=load(PUB/f'results/admission/chem_{name}.npz','ids','features')
 candidates=np.where(chem['features'][:,:,0]>0,chem['ids'],-1)
 pool=np.column_stack((ids[:,:12],candidates))
 for k in CHEM+(('direct_union','direct_weak') if active else ()):
  check=union if k=='direct_union'else z[k]
  for i in range(0,s.n,4096):
   a=slice(i,i+4096)
   assert np.any(check[a,:,None]==pool[a,None,:],axis=2).all()
def predictions(s,folder='staged',policies=MAIN,seats=True):
 path=PUB/f'results/{folder}/{s.name}.npz'
 m=journal(folder+'_'+s.name,path)
 z=load(path)
 assert str(z['source_sha'])==s.source and str(z['axis_sha256'])==FULL
 assert np.array_equal(z['query_origin'],s.back)
 if s.name in HELD: assert np.array_equal(z['fold'],s.fold)
 if s.name=='offaxis_bdb':policies=FIXED_LARGE
 ordered={k:sc._top(z[k],s.n,AXIS)for k in policies}
 assert all(v.shape==(s.n,10)for v in ordered.values())
 spec=dict(path=path.relative_to(BASE).as_posix(),prediction_sha=sha(path),
  journal_sha=sha(PUB/f'journal/{folder}_{s.name}.json'),fold_sha=s.details.get('fold_sha',''),
  seat_validation=seats)
 if seats:
  info,ids=verify_seats(s,ordered,include_ids=True)
  spec.update(info);role_checks(s,z,m,ids)
 return ordered,spec

def verify_seats(s,ordered=None,include_ids=False):
 receipt=PUB/f'journal/seats_{s.name}.json'
 root=PUB/f'results/seats/{s.name}'
 record=json.loads(receipt.read_text('utf8'))
 meta=record['spec']
 assert meta['panel']==s.name and meta['source']==s.source and meta['axis']==FULL
 assert meta['fit']==s.details['fit_sha'] and meta['bank']==s.details['fit']
 assert meta['check']['reviewed']==s.details['rows']
 assert meta['chemistry']==sha(PUB/f'results/admission/chem_{s.name}.npz')
 files={k.replace('\\','/'):v for k,v in record['files'].items()}
 parts=sorted(root.glob('p*.npz'))
 assert len(files)==2*len(parts)and len(parts)>0
 start=0;accum={k:[]for k in FIX};ids=[]
 for part in parts:
  rec=part.with_suffix('.json')
  r=json.loads(rec.read_text('utf8'))
  assert r['spec']==meta and r['hash']==files[part.relative_to(BASE).as_posix()]==sha(part)
  assert files[rec.relative_to(BASE).as_posix()]==sha(rec) and r['start']==start
  d=load(part,'ids',*FIX)
  interval=slice(start,start+len(d['ids']))
  window={k:d[k]for k in FIX}
  if ordered is not None:
   for k in FIX:assert np.array_equal(ordered[k][interval],window[k])
   window.update({k:v[interval] for k,v in ordered.items()if k not in FIX})
  else:
   for k,v in window.items():accum[k].append(v)
  verify_rules(d['ids'],window,s.direct)
  if include_ids:ids.append(d['ids'])
  start=interval.stop
 assert start==s.n
 info=dict(seat_blocks=len(parts),seat_sha=sha(receipt),extra_unreviewed=meta['check']['extra_nonreviewed'])
 if include_ids:
  if ordered is not None:return info,np.concatenate(ids)
  return {k:np.concatenate(v)for k,v in accum.items()},info,np.concatenate(ids)
 return info if ordered is not None else ({k:np.concatenate(v)for k,v in accum.items()},info)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('panels',nargs='*')
 parser.add_argument('--seats',action='store_true')
 opt=parser.parse_args()
 for name in opt.panels or PANELS:
  sample=build(name)
  if opt.seats: pol,meta=verify_seats(sample)
  else: pol,meta=predictions(sample)
  stamp(name,meta)
