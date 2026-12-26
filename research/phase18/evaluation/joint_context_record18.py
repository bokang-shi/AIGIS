"""Audit library evidence and historical paired contrasts from exact signed outputs."""
from joint_panel_record18 import *
from joint_context_run18 import ANCHORS
from joint_context_vote18 import CASCADE,parent
from joint_context18 import SCORES
import joint_matched18 as model
import argparse
LATE=HERE/'supported_review'
TRACK='95f8d86ca661d22c4bde62a46822d444c41b277b1a499eee0d63f41c771d7550'
BRANCH='fc31c52c4e4c46cdd468ecc9717dd5f088211a252a8ad33390759e13c9eaacdc'
METRICS=('map10','study','macro','A','W','A1','W1','targets','first','recall')
def collect():
 scripts={};deps={};out={};track={};jobs=[]
 def register(p,h=None):
  k=p.relative_to(BASE).as_posix()
  actual=sha(p)
  if h is not None:assert h==actual,p
  deps[k]=actual
  return actual
 def modelpart(k,h=None,frozen=False):
  home=LATE if frozen else HERE
  code=sha(home/k)
  if h:assert h==code,k
  if k in scripts:assert scripts[k]==code
  scripts[k]=code
 def take(f,h=None):
  register(f,h)
  return jsonread(f)
 def tables(d,seal,key):
  a={}
  for k,digest in seal[key].items():
   p=d/(k+'.tsv')
   register(p,digest);a[k]=lab(p)
   assert seal['counts'][k]==len(a[k])
   assert all(x['mode']==seal['mode']for x in a[k])
  return a
 def subset(t,k=METRICS):
  return {f:t[f]for f in k}
 def same(a,b):
  for k in METRICS:close(a[k],b[k])
 def paired(look,comparisons):
  for r in comparisons:
   code=same_rows(r)
   a=look[code];b=look[(*code[:2],r['reference'])]
   for k,v in [('delta','map10'),('dA','A'),('dW','W'),('dA1','A1'),('dW1','W1'),('study_delta','study'),('macro_delta','macro'),('target_delta','targets')]:
    if k in r:close(r[k],float(a[v])-float(b[v]))
   for v in ('A','W'):
    if 'gain_'+v in r:assert int(r['gain_'+v])-int(r['loss_'+v])==int(r['d'+v])
 def build(items):
  m={same_rows(r):r for r in items}
  assert len(m)==len(items)
  for r in items:assert int(r['full'])==int(not r['method'].startswith('offer_'))
  return m
 modelpart('joint_lineage_sources.json',TRACK)
 modelpart('joint_supported_baseline.json',BRANCH)
 modelpart('joint_review_separation.json')
 modelpart('joint_context_record18.py')
 for k in ('test_joint_context18.py','test_joint_matched18.py','joint_context_probe18.py','joint_context_vote_probe18.py'):
  modelpart(k)
 modelpart('joint_matched_integration18.py',frozen=True)
 release=jsonread(HERE/'joint_review_separation.json')
 head=jsonread(HERE/'joint_supported_models.json')
 for k,v in head['heads'].items():register(L/'fit'/(k+'.txt'),v)
 for k,v in head['receipts'].items():register(L/'fit'/(k+'.json'),v)
 aggregate={};ref={}
 for mode in CONDITIONS:
  forward=mode.startswith('forward')
  controls=L/'family_support'/mode
  base=take(controls/'checks.json');fixed=take(controls/'orders.json',base['orders'])
  assert fixed['mode']==mode and fixed['lineage']['packet']==PACKET
  register(controls/'metrics.tsv',base['files']['metrics'])
  old={same_rows(r):r for r in lab(controls/'metrics.tsv')}
  d=L/'series_context'/mode
  seal=take(d/'checks.json');raw=take(d/'orders.json',seal['orders'])
  assert seal['mode']==raw['source']['mode']==mode
  src=raw['source']
  assert src['prior']==base['orders']and src['roster']==fixed['lineage']['subjects']
  for arm,h in src['views'].items():register(BASE/'publication/results/horizon'/('aggregate_'+arm+'.npz'),h)
  register(D/'registration.npz',src['registration'])
  for k,v in src['files'].items():modelpart(k,v)
  assert set(raw['entrants'])==set(ANCHORS)|set(CASCADE)|{'offer_'+k for k in (*SCORES,'original')}
  for k in ANCHORS:assert raw['entrants'][k]==fixed['ranks'][k]
  for k in CASCADE:assert raw['verified'][k]['parent']==parent(k)
  q=tables(d,seal,'outputs');look=build(q['summary'])
  assert set(v['method']for v in q['summary'])==set(raw['entrants'])
  for key,r in look.items():
   if key in old:same(r,old[key])
   if key[0]=='supported_late'and key[2]in CASCADE:same(r,look[(*key[:2],parent(key[2]))])
   if int(r['depth'])==10:
    for k,v in [('active_depth','A'),('weak_depth','W'),('breadth_depth','targets')]:close(r[k],r[v])
  paired(look,q['effects'])
  groups={}
  for row in q['targets']:groups.setdefault(('offaxis',row['scope'],row['method']),[]).append(row)
  for key,values in groups.items():
   r=look[key]
   assert len(values)==len(set(v['protein']for v in values))==int(r['proteins'])
   assert sum(int(x['A'])>0 for x in values)==int(r['targets'])
   close(r['map10'],sum(float(x['map_credit'])for x in values))
   for k,u in [('A','A'),('first','A1'),('broad_A','active_depth')]:close(sum(int(x[k])for x in values),r[u])
  for k,v in q.items():aggregate.setdefault('context_'+k,[]).extend(v)
  jobs.append(dict(mode=mode,task='series',job=seal['job'],orders=len(raw['entrants']),rows=fixed['rows'],observations=sum(seal['counts'].values())))
  d=L/'matched_fields'/mode
  book=take(d/'checks.json');sets=take(d/'orders.json',book['orders'])
  assert book['mode']==sets['mode']==mode and sets['packet']==PACKET
  assert sets['binding']==sha(HERE/'joint_supported_models.json')
  previous=take(L/'extension'/mode/'orders.json',sets['prior'])
  source=take(L/'direct'/(mode+'.json'),sets['source'])
  assert sets['order']==src['roster']==source['order']==previous['subjects']
  assert sets['rows']==fixed['rows']==source['rows']
  for k,h in sets['code'].items():
   assert release['snapshot'][k]==h
   modelpart(k,h,True)
  for k in ('correct','broad'):assert sets['members'][k]==raw['entrants'][k]==previous['orders'][k]
  for k,v in [('local_local','self'),('credit','credit')]:
   assert sets['members']['offer_'+k]==source['fields'][v]
  stable=[sets['gallery'],sets['members']['independent'],sets['signals']['isolated'],sets['signals']['without'],
       raw['entrants']['offer_original'],raw['entrants']['offer_individual']]
  if forward in ref:assert ref[forward]==stable
  ref[forward]=stable
  z=tables(d,book,'results');points=build(z['metrics'])
  assert set(v['method']for v in z['metrics'])==set(sets['members'])
  for key,r in points.items():
   if key in look:same(r,look[key])
   if key[0]=='offaxis' and key[2]not in ('broad','independent'):same(r,look[(*key[:2],'correct')])
   if key[0]=='supported_late' and not key[2].startswith(('roles_','offer_')) and key[2]not in ('broad','independent'):
    for t in ('A','W','targets','recall'):close(r[t],look[(*key[:2],'correct')][t])
  paired(points,z['contrasts'])
  for r in z['assay']:
   close(float(r['model'])-float(r['base']),r['delta'])
   assert int(r['units'])<=int(r['available_units'])and int(r['comparisons'])<=int(r['available_comparisons'])
   assert int(r['nom_A'])+int(r['nom_W'])==int(r['candidates'])<=int(r['single_study_pairs'])
  for k,v in z.items():aggregate.setdefault('matched_'+k,[]).extend(v)
  jobs.append(dict(mode=mode,task='matched',job=book['job'],orders=len(sets['members']),rows=sets['rows'],observations=sum(book['counts'].values())))
  track[mode]=dict(roster=sets['order'],prior=base['orders'],competition=seal['orders'],fields=book['orders'],choices=raw['data'],heads=sets['file'])
 for nm,v in {**aggregate,'context_jobs':jobs}.items():
  p=HERE/('joint_'+nm+'.tsv')
  out[p.name]=write_once(p,v)
 memo=dict(axis=AXIS,packet=PACKET,guard=GUARD,dependencies=deps,scripts=scripts,outputs=out,conditions=track)
 p=HERE/'joint_context_sources.json'
 if p.exists():assert jsonread(p)==memo
 else:write(p,memo)
 print('verified',len(deps),len(track),sha(p))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 collect()
