"""Independent transfer of archival receipts and compact Joint Prediction results."""
from joint_panel_audit18 import *
from joint_panel_apply18 import model_card
BASE=folder(True).parents[1]
L=BASE/'remote/publication/results/library_response'
D=BASE/'evaluation/broad_joint'
SCRIPTS=('joint_panel_record18.py','joint_panel_probe18.py','joint_panel_seal18.py',
         'joint_panel_check18.py','joint_broad_worker18.py','joint_panel_audit18.py','joint_panel_assets.json',
         'joint_panel_apply18.py','joint_panel_bank18.py','joint_panel_fit18.py','joint_panel_response18.py',
         'joint_panel_evidence18.py','joint_panel_policy18.py','test_joint_panel18.py',
         'joint_novel_apply18.py','joint_novel_api18.py','joint_novel_evidence18.py','joint_novel_fit18.py')
def lab(p):
 with p.open('r',newline='',encoding='utf8')as f:return list(csv.DictReader(f,delimiter='\t'))
def close(x,y):
 assert np.isclose(float(x),float(y),rtol=1.e-8,atol=1.e-11),(x,y)
def write_once(f,items):
 if not f.exists():export(f,items)
 assert len(items)==len(lab(f))
 for x,y in zip(items,lab(f),strict=True):
  assert set(x)==set(y)
  for k,v in x.items():assert y[k]==str(v),(k,v,y[k])
 return sha(f)
def same_rows(p):
 return tuple(p[k]for k in ('panel','scope','method'))
def audit(required=True):
 packet,base=ledger(True)
 assert base==D/'scorecard'
 deps={}
 def record(f,val=None):
  code=sha(f)
  if val is not None:assert code==val,f
  deps[f.relative_to(BASE).as_posix()]=code
  return code
 def code(q):
  for k,h in q.items():assert sha(HERE/k)==h,k
 def receipt(f,h=None):
  record(f,h);return jsonread(f)
 manifest=jsonread(SPEC);code(manifest['code'])
 for k,v in manifest['receipts'].items():record(BASE/'publication/journal'/(k+'.json'),v)
 for k,v in packet['files'].items():record(base/(k+'.npz'),v)
 record(base/'packet.json',PACKET)
 historical=receipt(D/'first_study/training.json',MODEL);code(historical['code'])
 assert historical['history']['overlap']==0
 for k,h in historical['inputs'].items():record(BASE/k,h)
 for k,q in historical['models'].items():record(D/'first_study'/(k+'.txt'),q['digest'])
 earlier=D/'report/summary.tsv'
 record(earlier,receipt(earlier.with_suffix('.json'))['files']['summary.tsv'])
 previous={(r['library'],*same_rows(r)):r for r in lab(earlier)}
 stats={}
 hist=[]
 for j in range(8):
  p=L/f'history/{j}.json';z=receipt(p);stats[str(j)]=sha(p)
  assert z['fold']==j and not z['pilot']and z['source']==SIG
  n=z['registered']['rows'];assert z['features']==[n,24,68]
  assert z['registered']['measured']==z['registered']['active']+z['registered']['weak']
  hist.append(dict(fold=j,job=z['job'],**z['registered'],**z['summary']))
 total=lambda k:sum(r[k]for r in hist)
 assert total('rows')==213310 and total('kept_A')==153595 and total('kept_W')==54448
 heads={}
 for tag in TASKS:
  path=L/'fit'/(tag+'.json')
  fit=receipt(path)
  assert fit['source']==SIG and fit['inputs']==stats and fit['tag']==tag and fit['script']==sha(HERE/'joint_panel_fit18.py')
  assert len(fit['columns'])==(35 if tag in ('without','isolated')else 68)
  assert len(fit['model'])==64 and fit['rounds']>0
  heads[tag]=sha(path)
 assert model_card(L)[0]==heads
 tables={k:[]for k in ('summary','effects','receptors')}
 statuses=[]
 approved=[]
 for mode in CONDITIONS:
  folder=L/'report'/mode
  if not (folder/'checks.json').exists():
   if required:raise FileNotFoundError(str(folder))
   continue
  js=[L/g/(mode+'.json')for g in ('direct','first_study','decisions')]
  a,b,c=map(receipt,js)
  assert a['models']==heads and b['models']==MODEL
  for k in ('rows','graph','order','assignment','mode','source'):assert a[k]==b[k],k
  assert a['source']==SIG and a['mode']==mode
  for z in (a,b):
   assert z['order']==z['fields']['index']
   code(z['code'])
  proof=receipt(folder/'checks.json')
  assert proof['assay']==packet['files']['evaluation']and proof['packet']==PACKET
  assert proof['orders']==sha(js[-1]) and proof['signatures']==c['signature']
  assert proof['job']==c['job']and proof['code']==sha(HERE/'joint_panel_audit18.py')
  sig=c['signature'];code(sig['code'])
  assert sig['solution']==MODEL and sig['packet']==PACKET and sig['conditions']==mode
  assert sig['source']==SIG and sig['inputs']==dict(direct=sha(js[0]),first_study=sha(js[1]))
  assert sig['rows']==a['rows']
  assert set(c['hashes'])==set(c['public']) and len(c['public'])==24
  assert not set(c['hashes']).intersection(c['diagnostic'])
  forecast=D/'forecasts'/(mode.split('_')[0]+'.json')
  prior=receipt(forecast,packet['screen']['predictions'][mode.split('_')[0]])
  record(forecast.with_suffix('.npz'),prior['data'])
  values={}
  for i,kind in enumerate(tables):
   f=folder/(kind+'.tsv');record(f,proof['output'][kind])
   values[kind]=lab(f)
   assert len(values[kind])==proof['counts'][i]and all(r['mode']==mode for r in values[kind])
  lookup={same_rows(r):r for r in values['summary']}
  assert len(lookup)==len(values['summary'])
  n=0
  for k,row in lookup.items():
   assert (row['competition']=='full')==(k[2]in c['public'])
   assert all(int(row[u])==q for u,q in packet['roles'][k[0]][k[1]].items())
   assert int(row['A'])<=int(row['active'])and int(row['W'])<=int(row['pairs'])-int(row['active'])
   assert int(row['targets'])<=int(row['proteins'])
   original=previous.get((mode,*k))
   if original and row['competition']=='full':
    for metric in ('map10','first','recall','A','W','targets'):
     close(row[metric],original[metric]);n+=1
  for row in values['effects']:
   k=same_rows(row);a0=lookup[k];b0=lookup[(k[0],k[1],row['reference'])]
   for column,v in [('delta','map10'),('study_delta','study'),('macro_delta','macro'),('dA','A'),('dW','W'),('target_delta','targets')]:
    close(row[column],float(a0[v])-float(b0[v]))
   assert int(row['gain_A'])-int(row['loss_A'])==int(row['dA'])
   assert int(row['gain_W'])-int(row['loss_W'])==int(row['dW'])
  for k in set(same_rows(r)for r in values['receptors']):
   detail=[r for r in values['receptors']if same_rows(r)==k]
   assert len(detail)==len(set(r['protein']for r in detail))==int(lookup[k]['proteins'])
   assert sum(int(r['A'])for r in detail)==int(lookup[k]['A'])
   assert sum(int(r['A'])>0 for r in detail)==int(lookup[k]['targets'])
   close(sum(float(r['map_credit'])for r in detail),lookup[k]['map10'])
  for key in tables:tables[key]+=values[key]
  statuses.append(dict(mode=mode,direct=a['job'],novel=b['job'],sealed=c['job'],rows=a['rows'],
      public=len(c['public']),diagnostic=len(c['diagnostic']),verified=n,scores=proof['counts'][0],
      contrasts=proof['counts'][1],receptors=proof['counts'][2]))
  approved.append(mode)
 print('Receipt joins',len(deps),'conditions',approved,flush=True)
 if not required:return
 assert sum(r['verified']for r in statuses)>=216
 outputs={}
 def deliver(name,arr):
  f=HERE/('joint_panel_'+name+'.tsv');outputs[f.name]=write_once(f,arr)
 deliver('history',hist);deliver('runs',statuses);deliver('summary',tables['summary']);deliver('effects',tables['effects'])
 deliver('receptors',[r for r in tables['receptors']if r['panel']=='offaxis'and r['mode']in ('mixed','forward','disjoint')])
 public=dict(axis=AXIS,guard=GUARD,signature=SIG,asset=MODEL,packet=PACKET,dependencies=deps,
             scripts={k:sha(HERE/k)for k in SCRIPTS},outputs=outputs,conditions=approved,history=stats,models=heads)
 f=HERE/'joint_panel_sources.json'
 if f.exists():assert jsonread(f)==public
 else:write(f,public)
 print('Record',sha(f),flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true')
 audit(not p.parse_args().partial)
