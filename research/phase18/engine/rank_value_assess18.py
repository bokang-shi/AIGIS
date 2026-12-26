"""A common ten positions shared between two delivery specialists.

The risk set, three-site reference panel and previous estimates are read from
signed archives. The only task-specific inputs during inference are one
molecule's arrays and the frozen catalogue. Labels enter metrics only.
"""
from metric_light18 import *
from rank_value_policy18 import *
from assay_audit18 import union_blocks,paired_ci
import argparse
HISTORY='61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44'
REGISTER=['e42f4dc030052d090e9171a2385d5a01857ab1d0017976b22c7922d175bc80bc',
 '03ff5d8b0fffda45b3a1c90133a591ba0e4c834577b9af3d23ce8e174a2ef1a8']
DIRECT='full_specific_rescue_2_paired'
TREE_MODES=('native','balanced','incidence','shuffled')
def resource(name):
 proof={}
 folder=R/'evaluation/alignment/common/screen'/name
 screen=folder/'screen.json';ref=folder/'orders.npz'
 assert sha(screen)==REGISTER[list(LATE).index(name)]and sha(ref)in screen.read_text()
 z=read(ref,'origin',*LEADS,'sign_priority','minimal_guard','explore')
 ix=z.pop('origin');proof['orders']=sha(ref)
 def verify(k,p):
  d=verified(k,False);assert d['files'][str(p.relative_to(R))]==sha(p)
  proof[k]=sha(J/(k+'.json'))
 p=O/'offer_orders'/name/(DIRECT+'.npz')
 verify('offer_assess_'+name+'_'+DIRECT,p)
 v=read(p,'origin','confidence','refine','sparing','balanced')
 assert np.array_equal(v.pop('origin'),ix)
 p=O/'timeline'/('slate_'+name+'.npz')
 verify('time_nominate_'+name,p);q=read(p,'origin',*SOURCES)
 assert np.array_equal(q.pop('origin'),ix)
 for k in q:q[k]=q[k][:,:12].astype('i4')
 p=O/'spatial/historical.npz';assert sha(p)==HISTORY
 h=read(p,'known','site_counts','cover_standard_counts')
 history=[h[k].sum(0).astype('f')for k in ('site_counts','cover_standard_counts')]
 risk=~h['known'];assert risk.sum()==18836
 assert not risk[v['refine']].any()and not risk[v['sparing']].any()
 assert all(risk[x].all()for x in q.values())
 # Strong direct order must be shared with the baseline references.
 for order in (z['sure'],z['minimal_first']):
  under=~risk[order];addr=under.cumsum(1)-1
  c=take(v['refine'],addr.clip(0))
  assert np.array_equal(c[under],order[under])
 return ix,z,v,q,risk,history,proof
def build(name):
 ix,z,v,q,risk,h,proof=resource(name)
 x=nominations(z,q,risk,h)
 sample=np.array([12,0,3,99,len(ix)-1,12])
 test=nominations({k:a[sample]for k,a in z.items()},{k:a[sample]for k,a in q.items()},risk,h)
 for k in x:
  for a,b in zip(x[k],test[k]):assert np.array_equal(a[sample],b)
  assert (np.diff(np.sort(x[k][0],axis=1),axis=1)>0).all()
 return ix,z,v,q,risk,x,proof
def outcomes(z,v,q,risk,x,more=None):
 base=v['refine'];g=support(v['confidence']);h=coherence(x)
 for k in ('sure','minimal_first','shield','sign_priority','empirical_first','minimal_guard','explore'):yield k,z[k]
 yield 'direct',base
 for k in ('early','empirical','committee','specificity','transfer','reverse','plain','shared','site'):
  new=x[k][0]
  yield k+'_only',new
  for route in ('sure','minimal_first','shield'):
   yield k+'_'+route,allocate(base,new,risk[z[route]])
  for code,offset in [('balanced',.1),('guard',-.48),('pursue',.65)]:
   score=g+offset+.48*h
   yield k+'_'+code,interleave(base,new,score,(1.77,1.12))
 if more:
  for k,o in more.items():
   for novel in ('committee','early','specificity','site'):
    new=x[novel][0]
    for dose,bonus in [('zero',0.),('tilt',.55),('safe',-.55)]:
     yield k+'_'+novel+'_'+dose,interleave(base,new,o+bonus,(1.72,1.25))
def scorecard(arm,d,m,rank,idx,risk,scope):
 q=d['q'];t=d['t'];y=d['y'];n=len(d['query_group'])
 top=np.broadcast_to(np.arange(10),(n,10)).copy();top[idx]=rank
 v,a,ok=performance(d,m,top)
 new=risk[top[np.unique(q[m])]]
 return dict(arm=arm,scope=scope,**v,new_first=new[:,0].mean(),new_mean=new.sum(1).mean()),a,ok
def extra(arm,d,keep):
 q=d['q']
 out={'all':keep}
 if arm=='offaxis':
  omit=~np.isin(q,q[d['acc']=='Q08211'])
  out.update(others=keep&omit,novel=keep&omit&population(arm)[1]['hard'])
 return out
def measure(name,tag='pilot',more=None):
 label='slot_measure_'+tag+'_'+name
 if(J/(label+'.json')).exists():verified(label);return
 start=time.time();ix,z,v,q,risk,x,proof=build(name)
 d,keep,loc=panel(name);assert np.array_equal(ix,loc)
 extra_cost=more(name,ix,v,x,proof)if more is not None else None
 rec=[];baseline={};groups=extra(name,d,keep)
 for method,rank in outcomes(z,v,q,risk,x,extra_cost):
  digest=hashlib.sha256(rank.astype('<i2').tobytes()).hexdigest()
  for scope,m in groups.items():
   row,a,ok=scorecard(name,d,m,rank,ix,risk,scope)
   if method=='sure':baseline[scope]=a
   row.update(policy=method,delta=(a-baseline[scope])[ok].mean(),digest=digest)
   rec.append(row)
 p=F/'slot_value'/(tag+'_'+name+'.tsv');table(p,rec)
 for r in sorted((v for v in rec if v['scope']=='all'and not v['policy'].endswith('_only')),key=lambda r:-r['map10'])[:4]:
  stamp(r['policy'],round(r['map10'],6),r['active_hits'],r['weak_hits'])
 done(label,[p],inputs=proof,reference=HISTORY,policy=sha(Path(__file__).with_name('rank_value_policy18.py')),
  reader=sha(Path(__file__)),rows=len(rec),scope=LATE[name],seconds=time.time()-start)
if __name__=='__main__':
 assert LOCAL and SCOPE=='publication'
 for n in LATE:measure(n)

