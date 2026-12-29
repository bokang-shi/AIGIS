"""Recheck outcome-table joins using only the signed whole-library baseline."""
import joint_fixed_eval18 as test
import joint_scope_verify18 as local
def main():
 m,y=test.prior.audit.labels(True);guard,risk=test.prior.before.load_guard(True)
 result=test.defaultdict(list)
 for mode in test.MODES:
  v,k=local.local_counts(mode);test.equal(k,~risk)
  for key in (*test.prior.scopes(mode),*test.OPTIONS):
   for a in test.ANCHORS:
    for stage in ('base','final'):
     v[key+'_'+a+'_'+stage]=v['whole_'+a+'_'+stage]
  test.change(v,mode,k,result)
  test.metrics(v,mode,k,m,y,guard,result)
 assert not any(x['changes']for x in result['exposure'])
 assert not any(x['delta']for x in result['effects'])
 for n,rows in result.items():assert len(set(tuple(sorted(x))for x in rows))==1
 print(test.sha(test.HERE/'joint_fixed_eval18.py'),{n:len(rows)for n,rows in result.items()})
if __name__=='__main__':main()
