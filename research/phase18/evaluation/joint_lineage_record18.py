"""Verify cold-start family votes, rank locks, permutations and signed aggregates."""
from joint_panel_record18 import *
from joint_panel_decide18 import BIND
import joint_lineage18 as pl
PILOT='6296f5c7d76038efffe30d4e6104d73ecb566d630b38790f10944e7457e5ba5d'
# Keep the comparisons relevant to publication and all original hashes.
NOTED=('rank','visible','keep','bridge','preserve','fourth','contrast','duet','enrichment')
def audit_lineage():
 prior=HERE/'joint_decision_sources.json'
 assert sha(prior)=='ab442f9fc1ec4fbc4c8e19fa818c198bace015d278e1dc6af725dc06da59dbea'
 dependency={};scripts={};output={};marker={};jobs=[]
 tables=dict(metrics=[],effects=[],targets=[])
 def takefile(f,h=None):
  code=sha(f)
  if h:assert code==h
  dependency[f.relative_to(BASE).as_posix()]=code
  return code
 def book(f,h=None):takefile(f,h);return jsonread(f)
 def module(f,h=None):
  k=sha(HERE/f)
  if h:assert k==h
  scripts[f]=k
 takefile(BASE/'registry/full/pfam.npz',pl.PFAM)
 for nm in ('joint_lineage_integrity18.py','joint_lineage_opportunity18.py','joint_lineage_record18.py',prior.name):
  module(nm)
 for mode in CONDITIONS:
  root=L/'family_support'/mode
  log=book(root/'checks.json')
  head=book(root/'orders.json',log['orders']);a=head['lineage']
  assert head['mode']==log['mode']==mode and a['pfam']==pl.PFAM
  assert a['packet']==PACKET and a['ballot']==BIND
  for k,v in head['code'].items():module(k,v)
  ancestor=book(L/'extension'/mode/'orders.json',a['source'])
  signal=book(L/'direct'/(mode+'.json'),a['direct'])
  assert a['graph']==signal['graph'] and a['assignment']==signal['assignment']
  assert a['subjects']==ancestor['subjects']==signal['order']
  assert head['rows']==signal['rows']
  if mode=='mixed':
   certificate=hashlib.sha256(json.dumps(head['ranks'],sort_keys=True).encode()).hexdigest()
   assert certificate==PILOT,certificate
  unchanged=0
  for key,v in head['ranks'].items():
   if key in head['changes']:
    p=head['changes'][key]
    if key.split('_')[-1]not in ('bridge','promotion'):
     assert p['displaced']==0;unchanged+=1
   else:assert v==ancestor['orders'][key]
  marker[mode]=dict(roster=a['subjects'],voters=a['reference'],graph=a['graph'],staged=head['data'],orders=log['orders'])
  old=L/'extension'/mode
  receipt=book(old/'checks.json')
  takefile(old/'summary.tsv',receipt['outputs']['summary'])
  earlier={same_rows(r):r for r in lab(old/'summary.tsv')}
  q={}
  for name in tables:
   f=root/(name+'.tsv');takefile(f,log['files'][name]);q[name]=lab(f)
   assert all(r['mode']==mode for r in q[name])and len(q[name])==log['counts'][name]
  look={same_rows(r):r for r in q['metrics']}
  assert len(look)==len(q['metrics'])
  assert set(r['method']for r in q['metrics'])==set(head['ranks'])
  for key,r in look.items():
   k=key[2]
   if key in earlier:
    for t in ('map10','A','W','A1','W1','targets','first','recall'):close(r[t],earlier[key][t])
   if k in head['changes']and key[0]=='supported_late'and k.split('_')[-1]not in ('bridge','promotion'):
    ref=look[(*key[:2],head['changes'][k]['parent'])]
    for t in ('map10','A','W','A1','W1','targets','first','recall','study','macro'):close(r[t],ref[t])
  for e in q['effects']:
   key=same_rows(e)
   left=look[key];right=look[(*key[:2],e['reference'])]
   for c,v in [('delta','map10'),('dA','A'),('dW','W'),('target_delta','targets'),('study_delta','study'),('macro_delta','macro')]:
    close(e[c],float(left[v])-float(right[v]))
   for v in 'AW':assert int(e['gain_'+v])-int(e['loss_'+v])==int(e['d'+v])
  grouped={}
  for r in q['targets']:grouped.setdefault(('offaxis',r['scope'],r['method']),[]).append(r)
  for k,u in grouped.items():
   v=look[k]
   assert len(set(r['protein']for r in u))==len(u)==int(v['proteins'])
   assert sum(int(r['A'])for r in u)==int(v['A'])
   assert sum(int(r['A'])>0 for r in u)==int(v['targets'])
   close(sum(float(r['map_credit'])for r in u),v['map10'])
  jobs.append(dict(mode=mode,job=log['job'],rows=head['rows'],strategies=len(head['changes']),fixed=unchanged,**log['counts']))
  for k in tables:
   tables[k].extend(r for r in q[k]if r['method']not in head['changes'] or r['method'].split('_')[-1]in NOTED)
 for k,v in {**tables,'jobs':jobs}.items():
  path=HERE/f'joint_lineage_{k}.tsv'
  output[path.name]=write_once(path,v)
 master=dict(axis=AXIS,packet=PACKET,scripts=scripts,dependencies=dependency,outputs=output,identity=marker,local_order=PILOT)
 p=HERE/'joint_lineage_sources.json'
 if p.exists():assert jsonread(p)==master
 else:write(p,master)
 print('verified',len(dependency),len(jobs),sha(p))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 audit_lineage()
