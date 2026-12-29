"""Verify and reduce exploratory Joint Prediction receipts without new fits."""
from joint_broad_stats18 import *
from joint_broad_diagnostics18 import artifacts
from joint_broad_validate18 import LOCAL,RAW
import csv

def tsv(path):
 with path.open('r',encoding='utf8',newline='')as stream:
  return list(csv.DictReader(stream,delimiter='\t'))

def main():
 source=protocol()
 ledger=dict(axis=AXIS,guard=GUARD,contract=source['schedule'],storage={},dependencies={},modules={},outputs={})
 def checked(f,digest=None):
  h=sha(f)
  if digest is not None:assert h==digest,f
  for folder,label in [(H,'modules'),(DEST,'storage'),(ROOT,'dependencies')]:
   if f.is_relative_to(folder):
    ledger[label][f.relative_to(folder).as_posix()]=h
    return h
  raise ValueError(f)
 check=load(DEST/'validation.json')
 assert check['schedule']==source['schedule']
 assert check['checks']['canonical_count']==42800 and check['checks']['prior_only']==59
 assert check['checks']['same_positions']==5720160 and check['checks']['earlier_count']==21066
 checked(DEST/'validation.json',source['replay'])
 checked(H/'joint_broad_validate18.py',check['script'])
 checked(TRIAL,source['schedule'])
 plan=load(TRIAL)
 assert plan['axis']==AXIS and plan['guard']==GUARD
 checked(DEST/'pilot.npz',plan['pilot'])
 checked(PROFILE,plan['history'])
 checked(DEST/'input.json',plan['input'])
 checked(EXTERNAL/'peers.json',plan['remote'])
 peers=load(EXTERNAL/'peers.json')
 assert peers['job'].split('.')[0]=='325244'
 checked(EXTERNAL/'peers.npz',peers['expected'])
 inp=load(DEST/'input.json')
 assert inp['files']['chemistry.npz']==peers['source']
 assert inp['guard']==GUARD and inp['axis']==AXIS
 assert sum(x['rows']for x in inp['totals'].values())==47751
 for k,h in inp['files'].items():checked(DEST/k,h)
 for k,h in inp['authority'].items():
  p,c,f=resolution(k)
  checked(p/'screen.json',h)
  checked(p/'orders.npz',c['files']['orders.npz'])
  file=PUBLIC/'offer_orders'/k/'full_specific_rescue_2_paired.npz'
  checked(file,f[file.relative_to(ROOT).as_posix()])
 for record in (plan['script'],source['code'],inp['scripts'],peers['files']):
  for k,h in record.items():checked(H/k,h)
 for k in ('joint_broad_check18','joint_broad_diagnostics18','joint_broad_dose18','joint_broad_null18','joint_broad_record18'):
  checked(H/(k+'.py'))
 checked(RAW,check['raw']['raw'])
 for k,v in check['raw']['result'].items():
  assert v['rows']==100 and v['repeated']==4 and v['cells']==1000
  checked(DEST/('trace_'+k+'.json'),v['trace'])
 reg=LOCAL/'325234.json'
 checked(reg,'6ac2dcc0073082b0c2bc7c31b5f1a50d5dac42be8e44bd0e5ce29c24644e78fb')
 r=load(reg)
 assert r['complete']and r['success']and r['positions']==20000 and r['differences']==0
 assert r['source']==[check['raw']['raw']]
 checked(LOCAL/'expected.json',r['manifest'])
 expected=load(LOCAL/'expected.json')
 checked(LOCAL/'cases.json',expected['cases'])
 cases=load(LOCAL/'cases.json')
 assert cases['panel']==inp['authority']and cases['distinct']==96
 assert cases['inputs']==r['fixture']==expected['inputs']
 assert check['raw']['expected']==r['expected']==expected['expected']
 checked(LOCAL/'expected.npz',r['expected'])
 checked(LOCAL/'cases.npz',cases['ids'])
 checked(LOCAL/'test.tsv',cases['inputs'])
 for k,h in [('check',r['code']),('cases',cases['script']),('expected',expected['script'])]:
  checked(H/('broad_'+k+'18.py'),h)
 remaining=load(DESTINATION/'diagnostics.json')
 assert remaining['inputs']==artifacts()
 for k,h in remaining['inputs']['receipts'].items():
  checked(DEST/k,h)
  card=load(DEST/k)
  checked((DEST/k).with_suffix('.npz'),card['data'])
 assert len(remaining['inputs']['receipts'])==36
 for k,h in source['predictions'].items():
  checked(ROOT_OUT/(k+'.json'),h)
  note=verify(k,source['schedule'])
  assert note['rows']==47751
  checked(ROOT_OUT/(k+'.npz'),note['data'])
 for k in ('summary','bands','paired','diagnostics'):
  report=verify_report(k,source)if k!='diagnostics'else remaining
  checked(DESTINATION/(k+'.json'))
  for file,h in report['files'].items():checked(DESTINATION/file,h)
 leads=('sure_dual_agree','early_dual')
 controls=('early','sure','sure_dual_order','early_dual_order')
 selected=('identity','new_scaffold','no_leader','strict_excluded')
 def emit(k,source_name,choose):
  path=H/('joint_broad_'+k+'.tsv')
  rows=[v for v in tsv(DESTINATION/(source_name+'.tsv'))if choose(v)]
  assert rows
  with path.open('w',encoding='utf8',newline='')as fp:
   table=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
   table.writeheader();table.writerows(rows)
  ledger['outputs'][path.name]=sha(path)
  print(k,len(rows),end='  ')
 emit('summary','summary',lambda x:x['scope']in selected and
       (x['method']in leads or (x['method']in controls and x['library']in ('mixed','forward'))))
 emit('effects','contrasts',lambda x:x['scope']in selected and x['policy']in leads+controls[2:]and
       x['library']in ('mixed','forward','disjoint'))
 emit('capacity','dose',lambda x:x['scope']in selected)
 emit('nulls','null_summary',lambda x:True)
 emit('network','robustness',lambda x:x['scope']in selected and x['method']in leads)
 emit('movement','membership',lambda x:x['scope']in selected and x['method']in leads)
 emit('neighbours','bands',lambda x:x['scope']in selected and x['method']in leads)
 ledger.update(queries=47751,replay=check['raw']['independent'],traces=len(check['raw']['result']),
      same_edges=check['checks']['stable'],unchanged_positions=check['checks']['same_positions'],
      pbs=[325234,325244],protocols=len(STRESSES),sensitivity_jobs=len(remaining['inputs']['receipts']))
 path=H/'joint_broad_sources.json'
 dump(path,ledger)
 print('\n',len(ledger['storage']),'local receipts',len(ledger['modules']),'modules',sha(path))
if __name__=='__main__':main()
