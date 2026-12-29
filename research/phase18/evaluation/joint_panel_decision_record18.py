"""Check every aggregate, matched prior and source hash in Joint follow-up runs."""
from joint_panel_record18 import *
from joint_panel_decide18 import PRIOR,BIND,history
def audit_extension():
 prior=jsonread(HERE/'joint_panel_sources.json')
 assert prior['signature']==SIG and prior['packet']==PACKET
 meta,base=ledger(True)
 code={}
 deps={}
 def record(f,h=None):
  key=f.relative_to(BASE).as_posix()
  digest=sha(f)
  expected=prior['dependencies'].get(key)
  if expected is not None:assert digest==expected,key
  if h is not None:assert digest==h,key
  deps[key]=digest
  return digest
 def read_json(f,h=None):
  record(f,h)
  return jsonread(f)
 def modules(data):
  for key,h in data.items():
   assert sha(HERE/key)==h,key
   code[key]=h
 raw,reg=history(True)
 n=len(raw['sources'])
 assert n==47751 and np.bincount(raw['sources']).tolist()==[2651,45100]
 bind=read_json(D/'first_study/local.json',BIND)
 record(D/'first_study/local.npz',bind['header'])
 record(D/'registration.npz',bind['registration'])
 modules(bind['implementation'])
 assert bind['training']==MODEL
 for k in ('original','solo'):
  s=raw[k]
  assert s.shape==(n,12)and s.min()>=0 and s.max()<20429
  assert (np.diff(np.sort(s,axis=1),axis=1)>0).all()
 rows=[];all_tables={t:[]for t in ('effects','summary','receptors')}
 for mode in CONDITIONS:
  dest=L/'extension'/mode
  orders=read_json(dest/'orders.json');proof=read_json(dest/'checks.json')
  assert proof['orders']==sha(dest/'orders.json')
  assert proof['contract']==PACKET and proof['input']==orders['basis']
  sig=proof['input'];modules(sig['code'])
  assert sig['panel']==mode and sig['packet']==PACKET and sig['ballot']==BIND
  verified=read_json(L/'report'/mode/'checks.json',sig['prior'])
  original=read_json(L/('decisions/'+mode+'.json'),verified['orders'])
  direct=read_json(L/('direct/'+mode+'.json'),original['signature']['inputs']['direct'])
  assert orders['subjects']==direct['order']
  assert all(orders['orders'][k]==original['hashes'][k]for k in PRIOR)
  previous=L/'report'/mode/'summary.tsv'
  record(previous,verified['output']['summary'])
  ref={same_rows(r):r for r in lab(previous)}
  tables={}
  for key in all_tables:
   f=dest/(key+'.tsv');record(f,proof['outputs'][key])
   tables[key]=lab(f)
   assert len(tables[key])==proof['rows'][key]
   assert all(r['mode']==mode for r in tables[key])
   all_tables[key]+=tables[key]
  lookup={same_rows(r):r for r in tables['summary']}
  assert len(lookup)==len(tables['summary'])
  methods=set(orders['orders']);assert len(methods)==29
  assert {r['method']for r in lookup.values()}==methods
  matches=0
  for key,r in lookup.items():
   panel,scope,k=key
   assert all(int(r[c])==v for c,v in meta['roles'][panel][scope].items())
   assert 0<=int(r['A1'])<=int(r['A'])<=int(r['active'])
   assert 0<=int(r['W1'])<=int(r['W'])<=int(r['pairs'])-int(r['active'])
   assert int(r['targets'])<=int(r['proteins'])
   close(r['first'],int(r['A1'])/int(r['positive']))
   if k in PRIOR:
    for v in ('map10','first','recall','targets','A','W','study','macro'):
     close(r[v],ref[key][v]);matches+=1
   if k in ('correct','resolve'):
    for v in ('A','W','targets','recall'):close(r[v],lookup[(panel,scope,PRIOR[0])][v])
  for eff in tables['effects']:
   key=same_rows(eff)
   left=lookup[key];right=lookup[(*key[:2],eff['reference'])]
   for label,col in [('delta','map10'),('study_delta','study'),('macro_delta','macro'),('dA','A'),('dW','W'),('target_delta','targets')]:
    close(eff[label],float(left[col])-float(right[col]))
   for v in 'AW':
    assert int(eff['gain_'+v])-int(eff['loss_'+v])==int(eff['d'+v])
   assert float(eff['lo'])<=float(eff['hi'])
  for key in set(same_rows(r)for r in tables['receptors']):
   t=[r for r in tables['receptors']if same_rows(r)==key];m=lookup[key]
   assert len(t)==len(set(r['protein']for r in t))==int(m['proteins'])
   assert sum(int(r['A'])for r in t)==int(m['A'])
   assert sum(int(r['A'])>0 for r in t)==int(m['targets'])
   assert sum(int(r['active'])for r in t)==int(m['active'])
   close(sum(float(r['map_credit'])for r in t),m['map10'])
  rows.append(dict(mode=mode,job=proof['job'],subjects=direct['rows'],verified=matches,algorithms=len(methods),**proof['rows']))
  print(mode,rows[-1])
 out={}
 for key,entries in {**all_tables,'jobs':rows}.items():
  name='joint_decision_'+key+'.tsv'
  out[name]=write_once(HERE/name,entries)
 for name in ('joint_panel_sources.json','joint_panel_decision_record18.py'):
  code[name]=sha(HERE/name)
 manifest=dict(axis=AXIS,packet=PACKET,ballot=BIND,training=MODEL,dependencies=deps,scripts=code,outputs=out)
 f=HERE/'joint_decision_sources.json'
 if f.exists():assert jsonread(f)==manifest
 else:write(f,manifest)
 print('verified',len(deps),sum(r['verified']for r in rows),sha(f))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 audit_extension()
