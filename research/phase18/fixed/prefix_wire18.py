"""Numeric readers copied exactly from the validated sources by prefix_wire_build18.py."""
from completion_registry18 import *
from features import PAIRS,nested_source
import zipfile
DEV=RAW
PIN=PROOFS

assert sha(HERE/'completion_check18.py')=='e8763d1df4e6c605859b01f941b7cf2b55e3f9d81b0764f3ce6f1214a472775c'
DECLARATION='64121dbdcb0fc389684dc4b81b16d91d00ed4f639019c23b72d7504dc423c107'
EPDECL='263f09185f534f9c6cf807683b5fd9275fabf87f148e676c5e54b12347f9b2da'
DESIGN=REPORT/'completion_roles.json'
PANEL=SPACE/'slates.npz'
PROXY=REPORT/'completion_teacher.json'
PAIRED=REPORT/'molecular_contrast_paired.json'
ADJUNCT=B/'series/contrastive/paired.npz'
PAIR_PIN='eb974f0910c5d870efcb40da9075d3208e0e09abb26e87db64425547830fb094'
BENCH_HASH={'bank_dev.npz':'836f047c7e3cf0d5dbbe71568733d9bc41b43995e60e1b57c8c04c7ebf92ae3f','bank_later.npz':'68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73'}
CUT=18
MORE=12
def stamp(d):return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
def scores(verified,*keys):
 doc,p,_=verified;z=read(p,*keys)
 for k,v in z.items():
  assert digest(v)==doc['keys'][k]and np.isfinite(v).all()
 return z
def series(v,k,b):
 q=np.flatnonzero(b['safe'])
 d=scores(v,'query',*(f'adapt{k}_'+t for t in ('x','mass','targets')))
 np.testing.assert_array_equal(q,d['query'])
 post=d[f'adapt{k}_x'];targets=d[f'adapt{k}_targets'];mass=d[f'adapt{k}_mass']
 assert post.shape==(len(q),CUT+MORE,4)and targets.shape==(len(q),MORE)and mass.shape==(len(q),2)
 assert (np.diff(np.sort(targets,axis=1),axis=1)>0).all()
 assert targets.min()>=0 and targets.max()<T
 assert not np.any(targets[:,:,None]==b[f'slate{k}'][q,None,:])
 return targets,post.astype('f'),mass.astype('f')
def paired():
 assert sha(PAIRED)==PAIR_PIN
 card=json.loads(PAIRED.read_text());assert card['files'][ADJUNCT.name]==sha(ADJUNCT)and card['epochs']==10
 return read(ADJUNCT,'report','conditional')
def training(k,x):
 # Only the three eligible calibration folds contribute to fitted readouts.
 p=BANK/'bank_later.npz';assert sha(p)==BENCH_HASH[p.name]
 f=read(p,'pos','neg','fold','groups')
 np.testing.assert_array_equal(f['fold'],x['fold']);np.testing.assert_array_equal(f['groups'],x['groups'])
 permit=(x['fold']!=k)&x['safe'];y=np.zeros((N,TGT),'i1')
 for name,sign in [('pos',1),('neg',-1)]:
  values=f[name];kept=values[permit[values//TGT]]
  assert not y.flat[kept].any();y.flat[kept]=sign
 assert not y[~permit].any()
 return y
assert sha(HERE/'native_local_design18.py')=='089418b8240a0be4204dc44a4bb1b8d2348edb9dbc501471bb4fc40e89402a28'
ANCHORS=('leader','prior','first','record','anchor','order','mol_log','adjust_log','attention_log','state_log',
 'local_pos','local_neg','count_pos','count_neg','distant_pos','distant_neg','bio_struct_own','bio_function_own',
 'support','self_highgain','profile_highgain','self_highoppose','profile_highoppose','attention_dose','state_dose',
 'adjust_dose','attention_lane','adjust_lane','adjust_shift','adjust_instability','graph_struct_active',
 'graph_struct_response','graph_function_active','graph_function_response','contact','conflict','agree','measured',
 'source','local_unusual','prior_gap','leader_gap','mol_spread','mol_exchange','nearest','simW','simG','state_shift')
def route(k,g):
 if g==k:return 6+k
 return next(j for j,v in enumerate(PAIRS)if set(v)=={k,g})
def recover(x,k,g):
 j=route(k,g);p=nested_source(j,g)
 meta=p.parent/'identity.json';commit=p.parent/'committed.json'
 d=json.loads(meta.read_text());log0=json.loads(commit.read_text())
 assert d['group']==j and d['panel']==PIN[DEV.name]
 record,=[entry for entry in log0 if entry['fold']==g]
 assert record['sha256']==sha(p)and record['bytes']==p.stat().st_size
 z=read(p,'ids','names','query')
 query=z['query'];assert len(query)==record['rows']
 np.testing.assert_array_equal(query,np.flatnonzero(x['fold']==g))
 keep=x['safe'][query]
 q=query[keep].astype('i4')
 ids=z['ids'][keep]
 validate(ids,x['eligible'],pad=True);assert ids.shape==(len(q),72)
 # Sequential feature planes keep the full [204,n,72] payload off heap.
 columns={}
 with zipfile.ZipFile(p)as fp,fp.open('x.npy')as buf:
  fmt=np.lib.format;ver=fmt.read_magic(buf)
  header={(1,0):fmt.read_array_header_1_0,(2,0):fmt.read_array_header_2_0}
  shape,f,dt=header[ver](buf)
  assert shape==(204,len(query),72)and not f and dt==np.dtype('float32')
  for name in z['names'].tolist():
   block=buf.read(72*len(query)*4)
   if name in ANCHORS:
    columns[name]=np.frombuffer(block,dtype='f').reshape(len(query),72)[keep]
  assert not buf.read(1)
 assert set(columns)==set(ANCHORS)
 raw={key:columns[key]for key in ANCHORS}
 trace=dict(group=j,receiver=g,roster=digest(q),candidates=digest(ids),file=record['sha256'],committed=sha(commit),identity=sha(meta))
 return q,ids,raw,trace
