"""Replay the three external Joint policies against sealed raw-query traces."""
from joint_broad_check18 import *
import hashlib
RELEASE='2854b6ff99e84e7c'
UPSTREAM='AIGIS-18-Broad-0125a0a3b857e45466'
HOME=T.parent/'remote'
def compare(release=RELEASE):
 assert len(release)==16 and release.isalnum()
 report=HOME/f'publication/reports/package/library-{release}-100.json'
 evidence=HOME/f'publication/results/broad_joint/raw_{release}.json'
 journal=HOME/f'publication/journal/raw_library_{release}.json'
 src=load(journal);data=load(evidence);card=load(report)
 assert src['files']=={p.relative_to(HOME).as_posix():sha(p)for p in (report,evidence)}
 assert src['release_library']==card['release']==release and card['manifest']==src['manifest']
 assert card['eligible']==card['rows']==100
 assert card['queries']==sha(T/'broad/test.tsv')
 assert card['upstream']==UPSTREAM
 previous=load(DEST/'validation.json')
 assert data.keys()==card['profiles'].keys()==previous['raw']['result'].keys()
 profiles={}
 for method,rows in data.items():
  profile=hashlib.sha256(json.dumps([r['order']for r in rows]).encode()).hexdigest()
  assert profile==card['profiles'][method]
  assert all(r['eligible_reference_rows']==100 for r in rows)
  truth=load(DEST/f'trace_{method}.json')
  assert [r['query_id']for r in rows]==[r['query_id']for r in truth]
  for item in rows:
   implementation=item['implementation']
   assert set(implementation)=={'broad_joint.py','joint_broad_service18.py','joint_broad_identity18.py'}
   assert implementation['broad_joint.py']=='257c1f60ca82d99211bd26e76dcc9a270d2f395dc1f2ff97e281327f8fe9d2a6'
  check=verify(rows)
  assert method==check['method']and check['scorer']==[UPSTREAM]
  assert check['ranked_positions']==check['independent_positions']==1000 and check['max_error']==0.
  profiles[method]=dict(**check,profile=profile)
 totals={k:sum(v[k]for v in profiles.values())for k in ('ranked_positions','independent_positions','peers','values','flags')}
 assert totals['ranked_positions']==3000 and totals['independent_positions']==3000
 result=dict(orders=profiles,totals=totals,max_error=max(v['max_error']for v in profiles.values()),
   code={p:sha(H/p)for p in ('joint_broad_library18.py','joint_broad_check18.py','joint_broad_identity18.py','joint_broad_service18.py')},
   release=release,implementation=data[method][0]['implementation'],manifest=src['manifest'],queries=card['queries'],
   upstream=UPSTREAM,job=src['job'],seconds=card['seconds'],load_seconds=card['load_seconds'],
   files={**src['files'],journal.relative_to(HOME).as_posix():sha(journal)},validation=sha(DEST/'validation.json'))
 out=DEST/('comparison_'+release+'.json')
 if out.exists():assert load(out)==result
 else:dump(out,result)
 print(totals,'maximum error',result['max_error'],'receipt',sha(out))
 return result
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 compare()
