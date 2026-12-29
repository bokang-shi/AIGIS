"""Portable original ranker assessment consuming only sealed fit predictions.

This script evaluates stored out-of-group predictions. A fitted model is
never loaded for inference. Every archived decision stage is re-executed:
admission, dose, ordering, challenge, review and the independent memory gate.
No procedure is trained or tuned in this process.
"""
from rank_functions18 import *
from rank_sources18 import BRANCHES
from series_paths18 import compressed,digest
from aigis.phase17 import refinement
import gc
FROZEN=(RUN/'inputs/fixed' if ON_CX3 else OUT)
REMOTE=REPORT if ON_CX3 else OUT.parent/'remote/reports/fixed'
PACK=FROZEN/'rank_packet.npz'
STAMP=(FROZEN if ON_CX3 else REPORT)/'rank_packet.json'
MAP=(FROZEN if ON_CX3 else OUT/'breadth/concordance')/'ligand_projection.npz'
REVIEW=FROZEN/'review_scores.npz'
PIN='5fbfbc7cf62b82ce638442936f2c71980833bb927442d31456d65eff8cb6e70e'
MAP_PIN='e0867f0ad36ee808780888d12474496572fc07c7deb2ecdb944d88f04da6ef0a'
PARITY='75f7b2f386385bb48b41d32f3d6a80249f9f67971a2197503d953c2831483ab8'
FILES=('bench','admit','rank_sources18','rank_functions18','rank_replay18','series_paths18')
def setup():
 assert sha(STAMP)==PIN
 d=json.loads(STAMP.read_text())
 assert d['files'][PACK.name]==sha(PACK)
 assert sha(MAP)==MAP_PIN
 for filename,signature in d['incoming'].items():
  assert sha(FROZEN/filename)==signature,filename
 for filename,signature in d['banks'].items():
  assert sha(BANK/filename)==signature,filename
 for name,pin in SOURCE_DIGESTS.items():
  if name+'.py'in d['procedures']:assert pin==d['procedures'][name+'.py']
 for name in ('bench','admit'):assert sha(HERE/(name+'.py'))==SOURCE_DIGESTS[name]
 assert sha(HERE/'rank_functions18.py')=='f80fbcc0861105ee521e313c80c961a035cb1f077279efc1e72144a4cc28f4e2'
 a=bank();z=read(FROZEN/'scores.npz','ids','entry','priority','boost','challenge','conditional')
 c=read(PACK);calibration=c.pop('chemistry');coordinate=c.pop('index');effect=c.pop('value')
 assert set(c)==set(d['orders'])
 for k,v in c.items():
  validate(v,a['ok']);assert digest(v)==d['orders'][k]
 assert len(effect)==len(coordinate)==240639 and len(np.unique(coordinate))==len(coordinate)
 assert calibration.shape==(N,72)and coordinate.min()>=0 and coordinate.max()<N*2556
 assert np.isfinite(effect).all()and np.isfinite(calibration).all()
 p=bank(True)
 for key,x,reference in [('adapt_views',a['orig'],.75192544),('review',a['rank_review'],.75373542),('leader',c['annotated__enter'],.755688617)]:
  m=metrics(p,pooled_later(p,x))
  assert abs(m['map10'][p['n']>0].mean()-reference)<1.e-8,key
 return a,z,c,(calibration,coordinate,effect),d
def evidence_stage(q,k,z,a,arch,d):
 with np.load(REVIEW,allow_pickle=False)as f:
  packet={key:f[key][q]if key!='eligible'else f[key]for key in f.files}
 fixed=('eligible','ids','full_ids','similarity')
 fields={key:packet[key]for key in fixed}
 for name in ('adapted','full','fusion','pairs'):
  fields[name]={key[len(name)+1:]:v for key,v in packet.items()if key.startswith(name+'_')and key not in fixed}
 e=refinement.Evidence.from_scores(**fields)
 assert np.array_equal(e.eligible,a['ok'])
 v={key:x[q]for key,x in z.items()}
 idx,comp=np.divmod(arch[1],2556)
 use=a['fold'][idx]==k
 lookup=np.full(N,-1,'i4');lookup[q]=np.arange(len(q))
 assert np.all(lookup[idx[use]]>=0)
 costs=np.zeros((len(q),2556),'f')
 costs[lookup[idx[use]],comp[use]]=arch[2][use]
 cfg=d['models'][k]
 assert cfg['fold']==k and cfg['effect_digest']==digest(costs)and cfg['identities']==digest(q.astype('i4'))
 assert cfg['chemistry']==digest(arch[0][q])
 pre=[(slice(None),costs)]
 orig,review=through(v,pre,e,v['entry'],v['priority']+v['boost'])
 np.testing.assert_array_equal(orig,a['orig'][q]);np.testing.assert_array_equal(review,a['rank_review'][q])
 return e,pre,v
def memory(a):
 n=256;names=('active','weak','conditional','recorded')
 ids=np.full((N,n),-1,'i2');src=np.zeros((N,n),'i1')
 raw={k:np.zeros((N,n),'f')for k in names}
 for k in range(4):
  for r,seed in enumerate((53731,110047)):
   f=FROZEN/'memory'/f'memory_full_{k}_{seed}.npz';z=read(f)
   q=np.flatnonzero(a['fold']==k);np.testing.assert_array_equal(q,z['q'])
   assert tuple(z['tasks'])==names
   if r:np.testing.assert_array_equal(ids[q],z['ids']);np.testing.assert_array_equal(src[q],z['src'])
   ids[q]=z['ids'];src[q]=z['src']
   i,j=np.where(z['ids']>=0)
   for m,tag in enumerate(names):raw[tag][q[i],j]+=z['prediction'][:,m]/2
 validate(ids,a['ok'],pad=True);assert np.all((ids>=0)==(src>0))
 return ids,src,induced(raw)
def registration(kind,a):
 spec=BRANCHES[kind]
 folder=OUT/kind
 card=REMOTE/(kind+'_attach.json')
 attachment=json.loads(card.read_text())
 cfg=attachment['configuration']
 labels=cfg.get('labels',cfg.get('outcomes',attachment.get('labels')))
 assert labels==0 and cfg.get('file',cfg.get('code'))==spec['code'][kind+'_attach18']
 where={'spatial':'base','sibling':'molecule','coupled':'coordinates','motif':'addresses','project':'addresses','stereo':'addresses','assignment':'addresses'}[kind]
 assert cfg[where]==MAP_PIN
 f=folder/spec['file'];assert sha(f)==attachment['files'][f.name]
 data=read(f,'support','extra',*(['present','physical']if kind=='spatial'else ['present']if kind=='stereo'else[]))
 assert data['extra'].shape==(N,spec['width']-72)
 mask=data['present']if kind in ('spatial','stereo')else np.ones(N,bool)
 assert (mask[:,None]==(data['extra']>=0)).all()
 validate(data['extra'],a['ok'],pad=True)
 if data['support'].ndim==1:data['support']=np.column_stack((data['support'],np.zeros(TGT,'i4')))
 assert data['support'].shape==(TGT,2)
 addr=read(MAP,'packed','reverse','eligible');data.update(addr)
 np.testing.assert_array_equal(a['ok'],data['eligible'])
 methods=spec['order'];assert set(methods)==set(spec['methods'])and methods[0]=='base'
 return dict(kind=kind,z=data,mask=mask,directory=folder,tests=spec['tests'],methods=methods,spec=spec,card=sha(card))
def verify_fold(b,k,a,z,q):
 spec=b['spec'];folder=b['directory'];m=b['methods']
 path=folder/f'fit_{k}.npz';card=REMOTE/(spec['stem']+str(k)+'.json')
 rec=json.loads(card.read_text());cfg=rec['configuration']
 assert rec['signature']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 assert cfg['inputs']==b['card']and cfg['outer']==k and cfg['held_labels']==0
 assert cfg['bank']==sha(BANK/'bank_later.npz')and cfg['features']==spec['methods']
 assert cfg['order']==m and tuple(cfg['objectives'])==JOBS and cfg['original_queries']==len(q)
 assert cfg['code']==spec['code']
 # series_original stored its verified group vector as int64.
 group=a['groups'].astype('i8')
 assert cfg['held_groups']==digest(np.unique(group[q]))and cfg['training_groups']==digest(np.unique(group[a['fold']!=k]))
 assert not np.intersect1d(group[q],group[a['fold']!=k]).size
 assert len(cfg['sources'])==4 and {f['receiver']for f in cfg['sources']}==set(range(4))
 for f in cfg['sources']:assert f['outer']==k and f['exclusions']==sorted({k,f['receiver']})
 assert rec['files'][path.name]==sha(path) and len(rec['files'])==2*len(m)*len(JOBS)+1
 assert all(arm+'_'+task+ext in rec['files']for arm in m for task in JOBS for ext in ('.json','.txt'))
 rev=b['z']['reverse'][:,k]
 core=np.where(rev>=0,take(b['z']['packed'],rev),-1)
 ext=b['z']['extra'].copy()
 for start in range(0,N,320):
  sl=slice(start,start+320)
  dup=(ext[sl,:,None]==core[sl,None,:]).any(2)
  ext[sl]=np.where(dup,-1,ext[sl])
 ids=np.column_stack((core,ext))
 validate(ids,a['ok'],pad=True);assert digest(ids)==cfg['ids']
 v=read(path);np.testing.assert_array_equal(v['q'],q)
 np.testing.assert_array_equal(v['ids'],ids[q])
 np.testing.assert_array_equal(v['ids'][:,:72],z['ids'][q])
 assert tuple(v['heads'])==JOBS and set(v)==set(m)|{'q','ids','heads'}
 assert np.count_nonzero(v['ids'][:,72:]>=0)==cfg['external_placements']
 for key in m:
  assert v[key].shape==(*v['ids'].shape,len(JOBS))and np.isfinite(v[key]).all()
 return v,sha(card)
def ranked(a,z,blind,archive,d,b,quick=False):
 methods=b['methods'];width=b['spec']['width']
 orders={};ids0=np.empty((N,width),'i2');pins={}
 signs={name:np.empty((N,width),'f')for name in methods}
 for k in range(4):
  start=time.time()
  q=np.flatnonzero(a['fold']==k)
  v,pin=verify_fold(b,k,a,z,q);pins[str(k)]=pin
  ids=v['ids'];ids0[q]=ids
  e,pre,baseline=evidence_stage(q,k,z,a,archive,d)
  def append(x):return np.column_stack((x,np.full((len(q),width-72),-1.e6,'f')))
  trial,recheck=solve_extended(ids,pre[0][1],e,append(baseline['entry']),
       append(baseline['priority']+baseline['boost']),append(baseline['challenge']))
  np.testing.assert_array_equal(trial,a['orig'][q]);np.testing.assert_array_equal(recheck,a['rank_review'][q])
  missing=~b['mask'][q]
  offset=predict(v,'base')
  for arm in methods:
   head=condition(arm,v,missing,offset)
   signs[arm][q]=head['conditional']
   for policy,ranking in route(arm,head,offset,ids,baseline,e,pre,archive[0][q]):
    key=arm+'__'+policy
    if policy.startswith('source_'):
     if arm!='base':np.testing.assert_array_equal(ranking[missing],orders['base__'+policy][q[missing]])
    else:
     if arm=='base'and policy!='expanded':np.testing.assert_array_equal(ranking,blind['native_decisions'][q])
     ranking[missing]=blind['native_decisions'][q[missing]]
    if key not in orders:orders[key]=np.empty((N,10),'i2')
    orders[key][q]=ranking
   if quick and arm==methods[min(1,len(methods)-1)]:break
  del v,e,pre,baseline,head,offset;gc.collect()
  log('replayed historical stages',b['kind'],k,len(orders),round(time.time()-start,1))
 mem,origin,raw=memory(a)
 for arm in methods:
  for strategy,rule in MEMORY.items():
   key=arm+'__'+strategy
   value=exchange(a,mem,origin,raw,orders[arm+'__consensus'],rule)
   orders[key]=value
   if arm=='base':np.testing.assert_array_equal(value,blind['native_'+strategy])
   missing=~b['mask']
   np.testing.assert_array_equal(value[missing],blind['native_'+strategy][missing])
  if quick and arm==methods[min(1,len(methods)-1)]:break
 return orders,signs,ids0,pins
def fingerprint(orders):
 h=hashlib.sha256()
 for tag,v in sorted(orders.items()):h.update(tag.encode());h.update(v.astype('<i2').tobytes())
 return h.hexdigest()
def main(kind,quick=False):
 started=time.time()
 a,z,blind,archive,d=setup();b=registration(kind,a)
 log('registered choices',kind,b['methods'],len(archive[2]))
 orders,signs,ids,pins=ranked(a,z,blind,archive,d,b,quick)
 certificate=fingerprint(orders)
 if kind=='coupled':
  if not ON_CX3:
   earlier=read(OUT/'coupled/decisions.npz')
   assert fingerprint(earlier)==PARITY
   for name,val in orders.items():np.testing.assert_array_equal(val,earlier[name])
  if not quick:assert certificate==PARITY,certificate
 log('verified independent decision replay',kind,len(orders),certificate)
 if quick:return
 assert len(orders)==10*len(b['methods'])
 if ON_CX3:out=b['directory']/'portable_decisions.npz'
 else:out=b['directory']/'local_portable_decisions.npz'
 bundle=compressed(out,**orders)
 signal,supply=joined_signs(b,a,z,ids,signs)
 del signs;gc.collect()
 rows=paired(b,a,orders,ids,blind)
 stem=kind+'_portable'
 paths=[bundle]+[table(stem+'_'+key,vals)for key,vals in dict(**rows,measured=signal,supply=supply).items()]
 done(stem,paths,code={f:sha(HERE/(f+'.py'))for f in FILES},controls=PIN,configuration=b['spec'],inputs=b['card'],
    fits=pins,orders=len(orders),hash=certificate,total=N,covered=int(b['mask'].sum()),seconds=time.time()-started,
    notes='Group-excluded development replay. Native and review ranker re-executed exactly through dose, challenge, review and memory. Earlier orders unchanged. The same AP is implemented independently twice.')
 for rec in sorted((v for v in rows['summary']if v['scope']=='pooled'),key=lambda x:-x['map10'])[:6]:
  print(rec['name'],*[round(rec[k],6)for k in ('map10','map10_delta','map10_low','map10_high','active_delta','weak_delta')])
 log('portable historical replay complete',kind,round(time.time()-started,2))
if __name__=='__main__':main(sys.argv[1],'--quick'in sys.argv)
