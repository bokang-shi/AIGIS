"""Verify the held chemistry/paper OOF arm, without importing any estimator.

The control permits calibration examples for the same receptor on other
compounds, as long as those compounds are in a different connected fold.
All operational rankings remain competition over the same slate. The
crossed arm removes additional training rows, changes the list composition
and uses unlabelled reference molecules for calibration. It is not a
single-feature ablation.
"""
from rank_depth_data18 import *
from wide_inputs_audit18 import chemistry_flags,PACK,array_digest
from wide_orders18 import verify_inventory,descriptive

ARMS=('rich','unoriented','portable','balanced')
def columns(original,arm):
 assert arm in ARMS and len(original)==106
 assert not any(c.startswith(('gain_','align_random_','align_order_'))for c in original)
 remove=set()
 if arm=='portable':remove={'domain','peak','degree','spread','assigned_slot','adjusted','scaled_slot'}
 return [c for c in original if c not in remove and not(arm=='portable'and c.startswith('prior'))
      and not(arm=='unoriented'and c.startswith(('oriented_','align_contact_')))]

def regenerated(s,d):
 f=PACK/(s.name+'.npz');src=sm.load(f.with_suffix('.json'))
 assert src['sha256']==sha(f) and src['source']['source']==s.source
 z=load(f,'fold','ids','original','q','t','y','train_label','supported','query_origin')
 for k,x in [('fold',s.fold),('ids',d['ids'][:,:12]),('original',d['plain']),('supported',s.direct),('query_origin',s.back)]:
  sm.same(z[k],x)
 for k in 'qty':sm.same(z[k],getattr(s,k)[s.scopes['held_only']])
 q,t,y=(z[k]for k in 'qty')
 ids=d['ids'];n=s.n
 usable=ids>=0
 pair_feature=sc._pair_rank(ids,q,t)
 visible=pair_feature>0
 measured=np.zeros_like(usable);active=np.zeros_like(usable)
 rows=q[visible];slots=pair_feature[visible]-1
 assert len(np.unique(rows.astype('i8')*184+slots))==len(rows)
 measured[rows,slots]=True
 active[rows,slots]=y[visible]==1
 sm.same(np.where(measured[:,:12],active[:,:12].astype('i1'),-1),z['train_label'])
 group=chemistry_flags(s)
 for key,field in group.items():
  assert len(np.unique(np.column_stack((field,s.fold)),axis=0))==len(np.unique(field)),key
 assert len(np.unique(np.column_stack([s.study,s.fold[s.q[s.report_pair]]]),axis=0))==len(np.unique(s.study))
 has=level(n,q)>0
 for cf in range(5):
  seed=26317+23*cf
  tr=has&(s.fold!=cf);valid=usable&tr[:,None]
  u=np.random.default_rng(seed).random(ids.shape,dtype='f')
  u[:,:24]=0
  sampled=valid&((u<.195)|measured)
  assert not sampled[s.fold==cf].any()
  assert not (valid&measured&~sampled).any()
  sm.same(sampled.any(1),tr)
  train=sampled.any(1)
  measured_here=measured&sampled
  assert int((active&sampled).sum())>0
  yield dict(bank=s.name,targets=src['sha256'],fold=cf,seed=seed,train=count(train),groups=count(train),
      measured=count(measured_here),positive=count(active&sampled),choices=count(sampled),hash=array_digest(sampled))
  del u,sampled,valid,measured_here

def worker(name,arm,j,mask,cols,prep):
 path=OLDER/f'journal/widefit_{name}_{arm}_{j}.json'
 record=sm.load(path);sig=record['basis']
 assert record['job']!='local'and int(record['slot'])>=1
 assert dict(mask,columns=cols,arm=arm,source=prep,code=sha(H.parent/'engine/widefit18.py'))==sig
 expected=f'publication/results/widefit/{name}/{arm}/{j}/{name}.npz'
 assert len(record['files'])==9
 assert len(record['files'][expected])==64
 for head in ('report','sign','active','list'):
  for ext in ('json','txt'):
   assert len(record['files'][f'publication/models/wide/{name}/{arm}/{j}/{head}.{ext}'])==64
 if (OLDER.parent/expected).exists():assert sha(OLDER.parent/expected)==record['files'][expected]
 return sha(path)

def verify_scoring(s,d,ranks,frame,arm):
 held=s.scopes['held_only']
 assert len(frame)==len(frame[['rule','mode','depth']].drop_duplicates())
 assert set(frame['scope'])=={'held'}and set(frame['panel'])=={s.name} and set(frame['fit'])=={s.name}
 assert set(frame['arm'])=={arm}
 q=s.q[held];t=s.t[held];y=s.y[held]
 for key,w in ranks.items():
  rule,mode,width=key.split('__')
  hit=frame[(frame['rule']==rule)&(frame['mode']==mode)&(frame.depth==int(width))]
  assert len(hit)==1
  row=hit.iloc[0]
  obs=descriptive(w[held],q,t,y,s.n)
  assert row.hits10==obs['hits'].sum()and row.weak10==obs['weak'].sum()
  assert row.positive_queries==count(obs['z'])and row.proteins10==count(obs['hits'])
  assert row.weak1==count((w[held]==1)&(y==0))
  for a,b in [('MAP','map10'),('hit1','hit1'),('recall','recall10')]:
   assert np.isclose(obs[a],row[b],rtol=0,atol=1.e-12),(key,a)
 return len(ranks)

def chemistry(s,d,origin,arm):
 assert s.name in HELD and arm in ARMS and origin['source']==s.source
 name=s.name
 task=OLDER/f'journal/wideeval_{name}_{arm}_{name}.json'
 commit=sm.load(task)
 assert commit['job']!='local' and commit['arm']==arm and commit['fit']==name
 prep=origin['preparation']
 assert prep==commit['preparation']==sha(OLDER/f'journal/wide_{name}.json')
 base=sm.load(OLDER/f'journal/widecross_{name}_0_0.json')['basis']
 assert base['source']==prep
 cols=columns(base['columns'],arm)
 masks=list(regenerated(s,d))
 roster=[worker(name,arm,j,m,cols,prep)for j,m in enumerate(masks)]
 assert commit['model']==roster
 def verify(path):
  f=OLDER/path
  assert sha(f)==commit['files']['publication/'+path]
  return f
 f=verify(f'results/wideeval/{name}/{name}/{arm}.npz')
 tsvpath=verify(f'reports/wideeval/{name}/{name}/{arm}.tsv')
 a=load(f,'axis','source','original','origin','fold','name','fit','arm','supported','names','top')
 assert str(a['source'])==s.source and str(a['axis'])==FULL and str(a['name'])==str(a['fit'])==name
 assert str(a['arm'])==arm
 for k,v in [('origin',s.back),('fold',s.fold),('original',d['plain']),('supported',s.direct)]:sm.same(a[k],v)
 assert len(a['names'])==len(set(a['names']))==len(a['top'])==commit['rules']
 ranks={str(k):v for k,v in zip(a['names'],a['top'],strict=True)}
 w=verify_inventory(s,a,d['ids'],ranks,np.zeros(s.n,bool))
 table=pd.read_table(tsvpath)
 assert commit['rows']==len(table)
 checked=verify_scoring(s,d,w,table,arm)
 first=ranks[wide.key('consensus',12)]
 transfer=np.stack([ranks[wide.key(m,184,'transfer_only')]for m in XFR[:2]],1)
 protected=np.stack([ranks[wide.key(m)]for m in SUB[:6]],1)
 evidence=dict(d,top=transfer,heads=protected,consensus12=first,narrow=first,
        consensus184=ranks[wide.key('consensus')])
 note=dict(upstream=origin,models=roster,receipt=sha(task),verified=checked,files=commit['files'],
       masks=masks,columns=len(cols),script=sha(H.parent/'engine/widefit18.py'),assessment=sha(H.parent/'engine/wideeval18.py'))
 return evidence,note
