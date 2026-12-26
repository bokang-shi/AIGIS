"""Post-selection sensitivity to correlated retrieval endpoints.
No refits. Same grouped development rows and signs for every randomization.
"""
from intercept_export18 import *
TRIALS=8192
SOURCE=(('prefix_read','ranks.npz',24),('intercept_read','posterior_decisions.npz',40),('intercept_transfer','intercept_actions.npz',77))
def aggregate():
 files={}
 def load0(proof,name):
  p=REPORT/(proof+'.json')
  files[p.name]=sha(p);w=json.loads(p.read_text())
  assert w['files'][name]==sha(STORE/name)
  return read(STORE/name)
 exported=load0('intercept_export',ARCHIVE.name)
 groups,current,maps,members=sealed()
 for key in KEYS:np.testing.assert_array_equal(members[key],exported[key])
 assert len(members)==30
 exhibit=dict(members)
 for prefix,file,count in SOURCE:
  orders=load0(prefix,file)
  assert len(orders)==count
  for name,x in orders.items():exhibit[prefix+'::'+name]=x
 assert len(exhibit)==171
 for name,pin in BENCH_HASH.items():assert sha(BANK/name)==pin
 p=bank(True);y=p['signed'];pos=p['n']>0
 ref=p['orig'];scores=metrics(p,ref)
 slots=np.arange(1,11)
 def effects(x):
  validate(x,p['ok'])
  labels=y[np.arange(len(x))[:,None],x]
  active=labels>0
  ap=((active*active.cumsum(1))/slots[None,:]).sum(1)/np.maximum(p['n'],1)
  hit=active[:,0].astype('d');rec=active.sum(1)/np.maximum(p['n'],1)
  return np.column_stack((ap,hit,rec,active.sum(1),-(labels<0).sum(1)))
 base=effects(ref)
 np.testing.assert_allclose(base[:,0],scores['map10'],atol=1.e-12,rtol=0.)
 assert np.all(base[~pos,:3]==0.)
 scale=np.array([pos.sum()]*3+[1,1])
 g,ix=np.unique(p['groups'],return_inverse=True)
 stats=[]
 keys=list(exhibit);order_sha=[]
 contrasts=[]
 for label,x in exhibit.items():
  full=pooled_later(p,x)
  difference=effects(full)-base
  assert not difference[N:].any()
  contrasts.append(difference.sum(0)/scale)
  cluster=np.zeros((len(g),5),'d');np.add.at(cluster,ix.ravel(),difference)
  stats.append(cluster)
  order_sha.append(digest(full))
 # An identical forecast in two trials leaves the maximum statistic unchanged.
 cluster=np.stack(stats,axis=1)
 np.testing.assert_allclose(cluster.sum(0)/scale[None,:],np.stack(contrasts),atol=1.e-11,rtol=1.e-11)
 h=cluster/np.maximum(1.e-12,np.sqrt((cluster**2).sum(axis=0)))
 score=h.sum(axis=0);absolute=np.abs(score)
 raw=np.zeros_like(score,'i4');same=raw.copy();joint=raw.copy();expanded=raw.copy()
 rng=np.random.default_rng(68277)
 design=np.ascontiguousarray(h.reshape(len(g),-1))
 for _ in range(TRIALS//128):
  signs=2.*rng.integers(0,2,size=(128,len(g)),dtype='i1')-1.
  simulated=np.abs((signs@design).reshape(len(signs),len(keys),5))+1.e-10
  raw+=(simulated>=absolute).sum(0)
  same+=(simulated[:,:30].max(1)[:,None,:]>=absolute).sum(0)
  joint+=(simulated[:,:30].max((1,2))[:,None,None]>=absolute).sum(0)
  expanded+=(simulated.max((1,2))[:,None,None]>=absolute).sum(0)
 result=[];groups=[]
 for key in KEYS:
  j=keys.index(key)
  for k,end in enumerate(('map10','hit1','recall10','active','fewer_weak')):
   value=cluster[:,j,k]/scale[k];top=np.argsort(-np.abs(value),kind='stable')
   result.append(dict(policy=key,metric=end,delta=contrasts[j][k],changed_groups=int((np.abs(value)>1.e-12).sum()),
      favorable=int((value>1.e-12).sum()),unfavorable=int((value< -1.e-12).sum()),large_contribution=float(value[top[0]]),
      after_largest=float(value[top[1:]].sum()),after_five=float(value[top[5:]].sum()),
      raw=(raw[j,k]+1)/(TRIALS+1),within_metric_30=(same[j,k]+1)/(TRIALS+1),
      across_30x5=(joint[j,k]+1)/(TRIALS+1),across_171x5=(expanded[j,k]+1)/(TRIALS+1)))
  comp=pooled_later(p,exhibit[key])
  for label,mask in [('later',p['q']<N),('distant',(p['q']<N)&(p['sim']<.5)),
      *[(f'fold{r}',(p['q']<N)&(p['fold']==r))for r in range(4)]]:
   groups.append(row(p,key,comp,ref,label,mask,'adapt_views'))
 paths=[table('selected_review_randomization',result),table('selected_review_groups',groups)]
 done('selected_review',paths,code=sha(Path(__file__)),draws=TRIALS,seed=68277,proof=files,groups=len(g),
  development=BENCH_HASH,old=OLD,actions=len(exhibit),unique_orders=len(set(order_sha)),checked=KEYS,peak=reserve(),
  scope='Exploratory common group sign-flip sensitivity. Conditional on existing development outputs. Neither family covers previous research selection.')
 for d in result[:5]:log(d['metric'],*[round(float(d[k]),6)for k in ('delta','after_five','raw','within_metric_30','across_30x5','across_171x5')])
if __name__=='__main__':aggregate()
