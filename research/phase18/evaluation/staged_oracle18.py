"""Aggregate-only label-informed ceilings on authenticated, precommitted prefixes.

No query choices, fitted labels or per-candidate utilities leave this module.
No output here is a predictor or an input to the admission/training code.
"""
from staged_audit18 import *
import itertools
Q=2520  # exactly divisible by the rank at every position through K=10
BUDGET=10
SETS=[('unrestricted',0,10),('cap3_no_head',0,3),('head2',2,8),('head2_cap3',2,3),
      ('head3_cap2',3,2)]
def prefix(a):
 return np.pad(np.cumsum(a[:,:,:10],axis=2,dtype='i4'),((0,0),(0,0),(1,0)))
def solve(a,head=0,cap=10):
 """Exact AP and count bounds for every possible interleaving at depth ten.

 The two ceilings are optimized separately. An AP-optimal sequence need
 not maximize active returns. A fixed state has only one attainable cumulative
 active count, so it needs only the best preceding AP value.
 """
 if a.ndim!=3 or a.shape[1]!=2 or a.shape[2]<10 or a.dtype!=bool:raise ValueError('boolean evidence, two source lists, length>=10')
 if not 0<=head<=10 or not 0<=cap<=10:raise ValueError('bad quota')
 cum=prefix(a);n=len(a);limit=min(10-head,cap);bad=-1000000
 prev=np.full((n,limit+1),bad,'i4');prev[:,0]=0
 for depth in range(1,11):
  curr=np.full_like(prev,bad)
  for j in range(min(depth,limit)+1):
   i=depth-j
   if j>0 and i<head: continue
   gain=(cum[:,0,i]+cum[:,1,j])*(Q//depth)
   if i>0:curr[:,j]=prev[:,j]+gain*a[:,0,i-1]
   if j>0:curr[:,j]=np.maximum(curr[:,j],prev[:,j-1]+gain*a[:,1,j-1])
  prev=curr
 assert np.all(prev>=0)
 ix=np.arange(limit+1)
 npos=cum[:,0,10-ix]+cum[:,1,ix]
 ap=prev.max(1)/Q
 count_best=npos.max(1)
 assert (ap<=count_best+1e-8).all()
 return ap,count_best
def exact_test():
 rng=np.random.default_rng(338);n=55
 arr=rng.random((n,2,12))<.31;arr[0]=False;arr[1]=True
 for _,head,cap in SETS+[('direct',10,0),('all_but_head',6,9)]:
  ans=solve(arr,head,cap)
  best=np.zeros(n,'i8');num=best.copy()
  for sel in itertools.product([0,1],repeat=10):
   if any(sel[:head])or sum(sel)>cap:continue
   u=np.asarray(sel);r=(np.arange(10)+1);nt=u.cumsum()
   v=arr[:,u,np.where(u,nt,r-nt)-1]
   value=(v.cumsum(1)*v*(Q//r)).sum(1)
   best=np.maximum(best,value);num=np.maximum(num,v.sum(1))
  assert np.array_equal(ans[0],best/Q)and np.array_equal(ans[1],num)
 assert np.all(solve(arr[:1])[0]==0) and solve(arr[1:2])[0][0]==10
 print('Exhaustive interleaving check passed.')
def query_sum(amount,den,mask):
 return float((amount[mask]/den[mask]).mean())if mask.any()else np.nan
def summarize(s,ids,orders,scope,pairs):
 n=s.n;half=ids.shape[1]//2
 assert half==12 and np.isin(s.y,[0,1]).all()
 q=s.q[pairs];t=s.t[pairs];y=s.y[pairs]
 pos=(y==1);active=level(n,q[pos]);keep=active>0
 if not keep.any():return []
 cap=np.minimum(active,10);M=int(active.sum())
 r=sc._pair_rank(ids,q,t)
 rows=(r>0)&pos
 mark=np.zeros((n,2*half),bool)
 mark[q[rows],r[rows]-1]=True
 mark=mark.reshape(n,2,half)
 assert count(mark)==count(rows)
 assert count(s.direct[t[rows]])==count(mark[:,0])
 ten=mark[:,:,:10]
 upper=ten.sum((1,2))
 depth12=mark.sum((1,2))
 pool=np.minimum(10,upper)
 pool12=np.minimum(10,depth12)
 assert np.all(pool<=pool12)and np.all(pool12<=cap)
 base=dict(panel=s.name,scope=scope,queries_A=count(keep),A=M,D_A=count(s.direct[t[pos]]),
  T_A=count(~s.direct[t[pos]]),A_union_12x2=count(mark),A_union_10x2=count(ten),
  D_A_union10=count(ten[:,0]),T_A_union10=count(ten[:,1]),unreachable_pool12=M-int(depth12.sum()),
  unreachable_pool10=M-int(upper.sum()),any_union10=count(upper),over10_A=count(active>10))
 def score(tag,num,cnt,kind='label_oracle'):
  assert np.all(num<=cnt+1e-8)and np.all(cnt<=cap)
  return dict(**base,rule=tag,kind=kind,A10=int(cnt.sum()),micro=safe(int(cnt.sum()),M),
    recall10=query_sum(cnt,active,keep),map_all=query_sum(num,active,keep),
    map_capped=query_sum(num,cap,keep),any_active=count(cnt),any_rate=safe(count(cnt),count(keep)))
 rows=[score('perfect_rank',cap,cap),score('reorder_12x2',pool12,pool12),score('reorder_10x2',pool,pool)]
 for tag,h,c in SETS:
  bound,possible=solve(mark,h,c)
  assert (possible<=pool).all()
  rows.append(score(tag,bound,possible))
 # Verify fixed controls against signed prefixes. The original unprotected
 # receiver is a different transfer stream and is outside this permutation.
 controls={}
 for method,z in orders.items():
  if method=='receiver':continue
  rr=sc._pair_rank(z,q,t);m=sc._query_metrics(n,q,y,rr)
  num=np.nan_to_num(m['map10_all'])*active
  x=score(method,num,m['hits'],'frozen_baseline')
  assert np.isclose(m['map10'][keep].mean(),x['map_capped'])
  controls[method]=x
 known={r['rule']:r for r in rows}
 for method,bound in [('direct_only','head2_cap3'),('tail3','head2_cap3'),('cap3','cap3_no_head')]:
  z=controls[method];v=known[bound]
  assert z['A10']<=v['A10']and z['map_all']<=v['map_all']+1e-10,(method,z,v)
 return rows+list(controls.values())
def run_oracle(names,dest,strict=False):
 oracle=[];signed=[];missing=[]
 for name in names:
  if name not in PANELS:raise ValueError(name)
  if not (PUB/f'journal/seats_{name}.json').is_file():
   missing.append(name);continue
  s=build(name);orders,meta,ids=verify_seats(s,include_ids=True)
  signed.append(dict(**meta,**s.details))
  subset={PRIMARY(name):s.scopes[PRIMARY(name)]}
  if name in HELD:
   subset.update(held_only=s.scopes['held_only'],both_positive=s.scopes['both_positive'],same_study_positive=dual_active(s))
  if name=='offaxis':subset.update({k:s.scopes[k]for k in ('exclude_grant','novel_no_assembly','novel_focus')})
  if name in HELD:
   masks=exposures.panels(s);subset.update({k:masks[k]for k in ('both_banks_unseen','cross_bank_clean','both_banks_positive')})
  if name=='offaxis':subset.update(exposures.chronology(s))
  for scope,mask in subset.items():
   rows=summarize(s,ids,orders,scope,mask);oracle+=rows
   if scope==PRIMARY(name):stamp(name,[(r['rule'],r['A10'],round(r['map_all'],5))for r in rows[:7]])
 if strict and missing:raise FileNotFoundError(str(missing))
 if not oracle:return
 dest=out_dir(dest)
 tsv(dest/'ceilings.tsv',oracle)
 logjson(dest/'ceilings.json',dict(requested=list(names),missing=missing,panels=signed,gate=GATE_SHA,
   axis=FULL,summary_sha=sha(dest/'ceilings.tsv'),code_sha=sha(Path(__file__)),budget=BUDGET,scope='development',
   note='Aggregate only. Counts and AP are independent maxima over measured labels, not a predictor.'))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('names',nargs='*')
 ap.add_argument('--strict',action='store_true');ap.add_argument('--test',action='store_true')
 ap.add_argument('--out',type=Path,default=DEST/'oracle')
 op=ap.parse_args()
 if op.test:exact_test()
 else:run_oracle(op.names or PANELS,op.out,op.strict)
