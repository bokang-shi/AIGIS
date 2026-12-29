"""Independent parity and input separation checks for the library service."""
from joint_broad_forecast18 import *
import joint_broad_service18 as jt
import broad_check18 as comparator
from broad_cases18 import axis as accs
import json
CHECK=DEST/'validation.json'
LOCAL=T/'broad'
RAW=ROOT/'remote/publication/results/broad_replay/a1e9de54bdcbae38/answers.json'
def fields(a,ix):
 return {k:v[ix]for k,v in a.fields.items()}
def hash_order(x):
 return hashlib.sha256(np.ascontiguousarray(x,dtype='<i4').tobytes()).hexdigest()
def trace(a):
 m,r,acc,truth=comparator.ref()
 assert sha(RAW)=='650ba495ae90c5bb734415b0f084edd00f2cb18c7a93a8fc04134041260f51e7'
 rows=comparator.predictions(RAW)
 checked,deltas=comparator.check(rows)
 assert checked['success']and checked['complete']and not deltas
 ids={v:i for i,v in enumerate(r['query_id'])}
 order=np.array([ids[k['query_id']]for k in rows])
 cases=jt.records(rows,acc,a.known)
 for k in jt.FIELDS:np.testing.assert_array_equal(cases[k],truth[k][order])
 fp=np.empty((len(rows),5,256),'u1')
 raw=np.empty(len(rows),'U14');neutral=np.empty_like(raw)
 for name in PANELS:
  pick=np.flatnonzero(r['panel'][order]==name)
  ix=r['origin'][order[pick]]
  guard='conservative_'+name+'_query_keep'
  assert read(T/'publication_guard18.npz',guard)[guard][ix].all()
  parent=read(T/(name+'.npz'),'five','conn','neutral')
  fp[pick]=parent['five'][ix];raw[pick]=parent['conn'][ix];neutral[pick]=parent['neutral'][ix]
 output={};history={}
 original=json.dumps(rows,sort_keys=True)
 for mode,strategy in (('broad_sure','dual_agree'),('aligned_minimal_first','dual'),('broad_sure','dual_order')):
  prefix=mode+'_'+strategy
  z=jt.predict_records(rows,acc,a.known,fp,raw,neutral,baseline=mode,strategy=strategy)
  assert original==json.dumps(rows,sort_keys=True)
  y,h=jt.predict(cases,fp,raw,neutral,a.known,baseline=mode,strategy=strategy)
  np.testing.assert_array_equal([x['order']for x in z],acc[y])
  assert all(x['mode']=='Joint Prediction'and len(x['ranked'])==10 for x in z)
  assert all(len(set(row['order']))==10 for row in z)
  again=np.arange(len(rows))[::-1]
  reverse=jt.predict_records(rows[::-1],acc,a.known,fp[again],raw[again],neutral[again],baseline=mode,strategy=strategy)
  np.testing.assert_array_equal([x['order']for x in reverse[::-1]],acc[y])
  for k in ('direct','changed','new_identity','early_leader','peer_head','decision_value','confirmed_votes','peer_consensus'):
   np.testing.assert_array_equal([[slot['evidence'][k]for slot in x['ranked']]for x in z],h[k])
  rep,group,_=jt.canonical(fp,raw,neutral)
  for i,x in enumerate(z):
   donors=[k['row']for k in x['peers']]
   assert len(donors)==len(set(group[donors]))and not np.any(group[donors]==group[i])
   if not donors:np.testing.assert_array_equal(cases[mode][i],y[i])
   else:assert abs(sum(k['weight']for k in x['peers'])-1.)<2.e-6
  for p in checked['duplicates']:
   pair=[np.flatnonzero(r['query_id'][order]==p[k])[0]for k in ('first','second')]
   np.testing.assert_array_equal(y[pair[0]],y[pair[1]])
  out=DEST/('trace_'+prefix+'.json')
  if out.exists():assert load(out)==z
  else:
   # Keep the detailed pseudonymous traces in private runtime only.
   out.write_text(json.dumps(z,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
  history[prefix]=dict(rows=len(z),cells=y.size,changed=int((y!=cases[mode]).sum()),
       rank=hash_order(y),trace=sha(out),peer_input=int((h['trust']>0.).sum()),repeated=len(checked['duplicates']))
 return dict(raw=sha(RAW),expected=m['expected'],independent=checked['positions'],result=history)
def joint(a,d):
 # Rebuild the chemistry search for all unfamiliar-source rows, and separately
 # for a fresh chronological subset. Model roles can never affect an edge.
 ix=np.flatnonzero(a.sources==0)
 ids,val=jt.search(d.five[ix],d.raw[ix],d.neutral[ix])
 peer=a.peers[ix,MODES.index('source')]
 np.testing.assert_array_equal(peer,np.where(ids<0,-1,ix[ids]))
 np.testing.assert_array_equal(val,a.weights[ix,MODES.index('source')])
 def test(frame,selection,context=None):
  with np.load(ROOT_OUT/(frame+'.npz'),allow_pickle=False)as z:
   samples={}
   for k,v in (('broad_sure','dual_agree'),('aligned_minimal_first','dual')):
    y,h=jt.predict(fields(a,selection),d.five[selection],d.raw[selection],d.neutral[selection],
             a.known,baseline=k,strategy=v,context=context)
    code=KEYS[k]+'_'+v
    np.testing.assert_array_equal(y,z[code][selection])
    samples[code]=dict(rank=hash_order(y),traced=int((h['trust']>0).sum()))
   return samples
 ordinary=test('source',ix)
 early=np.flatnonzero(a.first==2024)
 eligible=np.flatnonzero(a.novel)
 rng=np.random.default_rng(SEED)
 near=a.weights[:,MODES.index('forward'),0]>.33
 pick=np.r_[rng.choice(eligible,40,replace=False),rng.choice(eligible[near[eligible]],40,replace=False),
      rng.choice(eligible[(a.sources[eligible]==0)&near[eligible]],30,replace=False)]
 context=(fields(a,early),d.five[early],d.raw[early],d.neutral[early])
 ids,w=jt.search(d.five[pick],d.raw[pick],d.neutral[pick],external=context[1:])
 np.testing.assert_array_equal(a.peers[pick,MODES.index('forward')],np.where(ids<0,-1,early[ids]))
 np.testing.assert_array_equal(a.weights[pick,MODES.index('forward')],w)
 forward=test('forward',pick,context)
 # Removing all other later queries cannot change a focal earlier-only score.
 single=test('forward',pick[:1],context)
 unchanged=0
 # With the identical baseline, adding the other source can only matter when
 # at least one retained neighbour changes above the fixed chemistry cutoff.
 j0=MODES.index('source');j1=MODES.index('mixed')
 m0=np.where(a.weights[:,j0]>CHEM,a.peers[:,j0],-1)
 m1=np.where(a.weights[:,j1]>CHEM,a.peers[:,j1],-1)
 fixed=(m0==m1).all(1)
 with np.load(ROOT_OUT/'mixed.npz')as h,np.load(ROOT_OUT/'source.npz')as p:
  for k in p.files:
   np.testing.assert_array_equal(h[k][fixed],p[k][fixed])
   unchanged+=int(fixed.sum())*10
 return dict(within=ordinary,earlier=forward,single=single,forward_queries=len(pick),in_source=len(ix),stable=int(fixed.sum()),
     affected=int((~fixed).sum()),same_positions=unchanged,prior_only=int(((a.chem['eligible']&3)==2).sum()),
     canonical_count=len(a.direct_reps),earlier_count=len(a.prior_reps))
def main():
 contract=freeze()
 a=remote(materials())
 for k in STRESSES:verify(k,contract)
 raw=trace(a)
 print('traces',raw,flush=True)
 same=joint(a,both())
 note=dict(stage='development-only pipeline acceptance',script=sha(__file__),schedule=contract,raw=raw,checks=same)
 if CHECK.exists():assert note==load(CHECK)
 else:dump(CHECK,note)
 print('checked',same,sha(CHECK),flush=True)
if __name__=='__main__':main()
