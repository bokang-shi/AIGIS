"""Build and verify a serving archive without saved evaluation inputs or outcomes."""
from bench import *
from series_paths18 import compressed,digest
import spatial_role18 as r
from spatial_role18 import witness as w,linked as n,mapping as a,views,build
import gc
SERVICE=w.STATS/'service'
PARENT='dec80600bf491b0939c59170a7ff11c660f40fc22534cb32f090040cd283a666'
PROOF=REPORT/'spatial_portable.json'
CASE='f1307e588a15141bb1828313a5fbb54a2a81dc31a70ca483abb8678edb14700a'
CODES=('bench','features','series_paths18','spatial_pilot18','spatial_build18','spatial_views18','spatial_basis18',
  'spatial_search18','spatial_attach18','spatial_nested18','spatial_role18','recognition18')
def sources():
 return {name:sha(HERE/name)for name in [s+'.py'for s in CODES]+['spatial_views18.cpp','spatial_search18.cpp']}
def registration():
 assert ON_CX3 and sha(PROOF)==PARENT
 p=json.loads(PROOF.read_text())
 assert p['orders']==100 and p['total']==N and p['covered']==17651
 assert p['inputs']==sha(a.TRACE)
 assert p['configuration']['code']=={f:sha(HERE/(f+'.py'))for f in n.SOURCES}
 assert tuple(n.FAMILIES['combined'])==r.SEARCH and tuple(n.OBJECTIVES)==r.STEPS
 for k in range(4):
  assert p['fits'][str(k)]==sha(REPORT/f'spatial_fit_{k}.json')
 return p
def native(k):
 card=json.loads((REPORT/f'spatial_fit_{k}.json').read_text())
 d=next(d for d in card['configuration']['sources']if d['receiver']==k)
 assert d['index']==6+k and d['exclusions']==[k]
 old=n.nested_source(6+k,k)
 assert d['sha']==sha(old)
 raw=read(old,'ids','query','x','names')
 cols=raw['names'].tolist();wanted=[cols.index(key)for key in n.COLUMNS]
 q=raw['query'];x=raw['x'][wanted].transpose(1,2,0).astype('f2')
 assert x.shape==(len(q),72,len(n.COLUMNS))
 f=w.FULL/f'fit_{k}.npz'
 assert sha(f)==card['files'][f.name]
 actual=read(f,'q','ids',*r.ARM)
 np.testing.assert_array_equal(actual['q'],q)
 np.testing.assert_array_equal(actual['ids'][:,:72],raw['ids'])
 return raw['ids'],x,q,actual
def trees():
 store={};pins=[]
 for k in range(4):
  path=REPORT/f'spatial_fit_{k}.json';rec=json.loads(path.read_text())
  pins.append(sha(path))
  assert rec['configuration']['held_labels']==0 and rec['configuration']['outer']==k
  for arm in r.ARM:
   for role in r.STEPS:
    f=w.STATS/'admission'/str(k)/(arm+'_'+role+'.txt')
    for p in (f,f.with_suffix('.json')):assert rec['files'][p.name]==sha(p)
    state=json.loads(f.with_suffix('.json').read_text())
    assert state['signature']==rec['signature']and state['task']==role and state['mode']==arm
    assert state['columns']==n.layout(arm)
    store[arm+'_columns']=np.array(state['columns'])
    store[f'f{k}_{arm}_{role}']=np.frombuffer(f.read_bytes(),dtype='u1')
 return compressed(SERVICE/'trees.npz',**store),pins
def pack():
 p=registration();start=time.time();z,parent=w.verify_basis(*r.SEARCH)
 graph,receivers,op,summary,allowed=w.connection(z)
 assert len(graph)==437456 and int(allowed.sum())==2117
 primary=[]
 raw=read(w.QUALITY,*[m+'_'+v for m in r.SEARCH for v in ('projection','mean')])
 transformed=compressed(SERVICE/'transforms.npz',**raw)
 support=np.zeros(2*TGT,'i4');support[receivers]=op['support']
 receiver=compressed(SERVICE/'receivers.npz',**op,receivers=receivers,support_matrix=support.reshape(2,TGT).T,
    eligible=allowed,identity=graph)
 for arm in r.SEARCH:
  root=REPORT/f'spatial_search_{arm}.json'
  audit=json.loads(root.read_text())
  assert audit['held_labels']==0 and audit['config']['source']==parent and audit['config']['groups']==digest(graph)
  assert audit['config']['historical']==summary
  data,query=w.decode(z,graph,arm)
  codes=np.rint(data*524288.).astype('i4');assert np.array_equal(data,codes.astype('d')/524288.)
  f=SERVICE/(arm+'.npy')
  atomic(f,lambda h:np.save(h,codes,allow_pickle=False))
  primary.append(f);del codes,data,query;gc.collect()
  log('sealed descriptor reference',arm,len(graph),f.stat().st_size,round(time.time()-start,2))
 heads,pins=trees();outputs=[transformed,receiver,heads,*primary]
 card=SERVICE/'manifest.json'
 jwrite(card,dict(files={f.name:sha(f)for f in outputs},scope=r.ROUTE,rdkit=build.rdBase.rdkitVersion,
    source=sources(),native_columns=n.COLUMNS,historical=summary,training_reports=pins,
    query_panel_in_package=False,roles=r.ARM,folds=4,parent=PARENT,
    instructions='Original historical chemistry. 72 upstream targets. Use a matching outer calibration. Ineligible conformers revert to the upstream chemistry-only adjustment.'))
 done('spatial_package',[card,*outputs],code=sha(Path(__file__)),seconds=time.time()-start,
      volume=sum(f.stat().st_size for f in outputs),scope=r.ROUTE,models=len(pins)*len(r.ARM)*len(r.STEPS),
      historical=summary,parent=PARENT,query_labels=0)
 log('sealed historical spatial candidate',sha(card))
 return sha(card)
def matched(z,q):
 pos=np.searchsorted(z['ids'],q+w.H)
 keep=pos<len(z['ids']);keep[keep]=z['ids'][pos[keep]]==q[keep]+w.H
 return pos[keep],keep
def projected(z,q):
 take0,inside=matched(z,q)
 out={}
 for name in r.SEARCH:
  h=np.load(w.VECTORS[name],mmap_mode='r')
  out[name]=np.ascontiguousarray(np.rint(w.standard(h[take0].astype('f')).astype('d')*524288.)/524288.)
 return inside,out
def verify(archive):
 start=time.time();p=registration()
 z,parent=w.verify_basis(*r.SEARCH)
 a0=read(a.MERGE,'context','physical','present','support')
 state=json.loads(a.TRACE.read_text());assert state['files'][a.MERGE.name]==sha(a.MERGE)
 assert state['configuration']['matrix']==sha(a.VALUES)
 bank=np.load(a.VALUES,mmap_mode='r')
 addr=a.rig()
 examples=RUN/'inputs/fixed/recognition_cases.npz'
 assert sha(examples)==CASE
 ex=read(examples,'rows','smiles','native')
 service=r.Geometry(SERVICE,digest=archive,fold=0)
 np.testing.assert_array_equal(service.support,a0['support'])
 proofs=[];cards=read(SERVICE/'trees.npz');seen=np.zeros(N,'i1')
 for k in range(4):
  models=r.learned(cards,k)
  ids,x,q,expected=native(k);seen[q]+=1
  rev=addr['reverse'][q,k]
  np.testing.assert_array_equal(ids,np.where(rev>=0,take(addr['packed'][q],rev),-1))
  total=0;changes=0
  for start0 in range(0,len(q),256):
   sl=slice(start0,start0+256);rows=q[sl];nrows=len(rows)
   y=bank[rows[:,None],np.maximum(rev[sl],0)]
   y[rev[sl]<0]=0
   data={key:v[rows]for key,v in a0.items()if key!='support'};data['support']=service.support
   head,signal=r.assess(models,ids[sl],x[sl],data,y,THREADS)
   for arm in r.ARM:
    for j,role in enumerate(r.STEPS):
     np.testing.assert_array_equal(head[arm][role],expected[arm][sl,:72,j])
     total+=int((ids[sl]>=0).sum())
   assert not signal[~data['present']].any()
   changes+=int((signal!=0.).any(1).sum())
  proofs.append(dict(fold=k,rows=len(q),values=total,changes=changes,head_mismatches=0))
  log('exact original score reproduction',proofs[-1],round(time.time()-start,2))
  if k==0:
   ix=np.searchsorted(q,ex['rows']);np.testing.assert_array_equal(q[ix],ex['rows'])
   test=x[ix];check={arm:expected[arm][ix,:72].astype('f')for arm in r.ARM}
   np.testing.assert_array_equal(ex['native'],ids[ix])
  del ids,x,expected;gc.collect()
 assert np.all(seen==1)
 strings=ex['smiles'].tolist();ids=ex['native'];q=ex['rows'];keep,coords=projected(z,q)
 raw=build.build(strings);np.testing.assert_array_equal(raw['status']==1,keep)
 with r.threadpool_limits(limits=THREADS):
  prop=service.project(views.subset(raw,keep))
  partial,matrix=service.prepare(raw,ids,coordinates=coords)
  h,signal=r.assess(service.models,ids,test,partial,matrix,THREADS)
  for arm in r.ARM:
   np.testing.assert_array_equal(np.stack([h[arm][j]for j in r.STEPS],axis=-1),check[arm])
  actual=service.score(strings,ids,test)
  singleton=service.score(strings[:1],ids[:1],test[:1])
  back=service.score(strings[::-1],ids[::-1],test[::-1])
 delta={}
 for name in r.SEARCH:
  err=abs(coords[name]-prop[name])
  delta[name]=dict(absolute_max=float(err.max()),changed=int((err>0).any(1).sum()),total=len(err))
 for trial,index in ((singleton,slice(0,1)),(back,slice(None,None,-1))):
  np.testing.assert_array_equal(trial.status,actual.status[index])
  np.testing.assert_array_equal(trial.agreement,actual.agreement[index])
  for arm in r.ARM:
   for role in r.STEPS:np.testing.assert_array_equal(trial.heads[arm][role],actual.heads[arm][role][index])
 errors={arm:int((np.stack([actual.heads[arm][j]for j in r.STEPS],axis=-1)!=check[arm]).sum())for arm in r.ARM}
 diff=abs(signal-actual.agreement)
 assert np.all(np.isfinite(diff))
 done('spatial_service_check',[],source=sha(Path(__file__)),files_manifest=archive,verified=proofs,
      sample=CASE,projection_delta=delta,changed_from_archived=errors,agreement_changed=int((diff!=0).any(1).sum()),
      agreement_max_abs=float(diff.max()),single_and_reversed_exact=True,seconds=time.time()-start,
      graph_native=service.graph_code,search_native=service.witness_code,parent=PARENT,query_outcomes=0)
 log('live structural comparisons',errors,delta,float(diff.max()))
if __name__=='__main__':
 archive=pack() if '--verify'not in sys.argv else json.loads((REPORT/'spatial_package.json').read_text())['files']['manifest.json']
 verify(archive)
