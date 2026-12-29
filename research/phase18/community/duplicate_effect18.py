"""Measure the effect of deterministic tie-breaking on the existing sample."""
from review18 import *
def study():
 info=verified('community_discrete')
 assert info['inputs']==sha(J/'community_recovery.json')and info['code']==sha(H/'discrete18.py')
 verified('community_recovery')
 earlier=read(ROOT/'decisions.npz','row','reference','reference__consensus','reference__tail')
 x=read(ROOT/'stable.npz','row','reference','tail','consensus')
 assert np.array_equal(earlier['row'],x['row'])and np.array_equal(earlier['reference'],x['reference'])
 comparisons=[];broken=[]
 for panel,a,keys,old,renew in cs.latest():
  j=a.locations;positive=a.count>0
  assert np.array_equal(a.lookup,x['row'][j])
  w=qa.sample(a.component,positive);q=qa.sample(a.component,np.ones(a.n,bool))
  def assess(orders):
   return cs.metrics(a.q,a.t,a.y.astype('i4')*2-1,a.n,a.count,orders)
  base=assess(x['reference'][j])
  for key in ('consensus','tail'):
   prev=earlier['reference__'+key][j];out=x[key][j]
   parent=assess(prev);met=assess(out)
   r=dict(panel=panel,policy=key,queries=a.n,positive=positive.sum(),changed_rows=(prev!=out).any(1).sum(),
     changed_positions=(prev!=out).sum(),active1=int(met['hit1'].sum()),old_active1=int(parent['hit1'].sum()))
   for name,v in met.items():
    rank=name in ('map10','hit1','hit10','recall10')
    r[name]=v[positive].mean()if rank else int(v.sum())
    r['old_'+name]=parent[name][positive].mean()if rank else int(parent[name].sum())
    m=qa.range0((v-base[name])[positive],w)if rank else qa.range0(v-base[name],q,a.n)
    r.update(zip((name+'_delta',name+'_low',name+'_high'),m))
    r[name+'_different']=int(np.count_nonzero(v-parent[name]))
   comparisons.append(r)
   for t in np.unique(a.t):
    items=a.t==t
    vals=dict(panel=panel,policy=key,t=int(t),active=int(a.y[items].sum()),weak=int((1-a.y[items]).sum()))
    for label,ranked in (('before',prev),('released',out)):
     rank=np.where(ranked[a.q[items]]==t,np.arange(1,11),11).min(1)
     for limit in (1,10):
      for y,title in ((0,'weak'),(1,'active')):
       vals[label+'_'+title+str(limit)]=int(((rank<=limit)&(a.y[items]==y)).sum())
    broken.append(vals)
 f=H/'validation/metrics.tsv';t=H/'validation/proteins.tsv'
 table(f,comparisons);table(t,broken)
 write(f.with_suffix('.json'),dict(code=sha(Path(__file__)),inputs=sha(J/'community_discrete.json'),summary=sha(f),proteins=sha(t)))
if __name__=='__main__':
 with threadpool_limits(1):study()
