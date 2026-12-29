"""Original top-ten challenge controls. No model fitting or outcome access."""
from bench import *
from series_paths18 import digest
from winner_program18 import families,FIXED
HISTORIANS=('calendar','observed')
ROLES=('enter','balanced','screen')
LEADERS={'calendar':'distilled__ordering__','observed':'point_graph__cautious__'}
DOMAINS=(64,0,2864,81,378,94)
OLD={'calendar':'45dcc3cd4cabb2d3d42a954d119fafac5411c530d449fbe126e5b0448632a6e3',
     'observed':'e9d872a89407767b4b3449140a8d66eb52f6a9cacd5fbd4c0180d591e44dbaf5',
     'native':'aac6555922b53e7e34a1889aff83751e3cf8776d1857e1663ce91a76ed31ce18'}
HISTORICAL=OUT/'series'if ON_CX3 else B/'series'
OBSERVED=(OUT if ON_CX3 else B.parent/'remote/results/fixed')/'observed/assessed/ordered.npz'
CALENDAR=HISTORICAL/('original/heads/bridge/calendar_spatial_stack.npz'if ON_CX3 else 'calendar_spatial_stack.npz')
BASELINE=FIXED/'scores.npz'
def references():
 packets={}
 for system,path in (('observed',OBSERVED),('calendar',CALENDAR)):
  assert sha(path)==OLD[system]
  k=LEADERS[system];r=read(path,*[k+role for role in ROLES])
  for role in ROLES:
   np.testing.assert_array_equal(r[k+'enter'][:,:5],r[k+role][:,:5])
   packets[system+'__'+role]=r[k+role]
 assert sha(BASELINE)==OLD['native']
 ids=read(BASELINE,'ids')['ids'];assert ids.shape==(N,72)
 return packets,ids
def position(rank,ids):
 meet=rank[:,:,None]==ids[:,None,:]
 assert meet.shape==(len(rank),10,72)and (meet.sum(2)<=1).all()
 index=np.where(meet.any(2),meet.argmax(2),-1).astype('i2')
 mapped=index>=0;assert np.array_equal(take(ids,index)[mapped],rank[mapped])
 return index
def swap(x,j):
 ii=np.arange(len(x));out=x.copy()
 out[ii,0]=x[ii,j];out[ii,j]=x[ii,0]
 return out
def gain(y,n):
 # Exact AP difference from exchanging first and j. Intermediate positives
 # move by one unit of precision denominator. No top-ten membership changes.
 first=(y[:,0:1]>0).astype('f8');alt=(y[:,1:]>0).astype('f8')
 j=np.arange(2,11)
 prev=alt.cumsum(1)-alt
 prior=(alt/j).cumsum(1)-alt/j
 return (alt-first)*(1.+prior-(1.+prev)/j)/np.maximum(n[:,None],1)
def controls():
 fam=families();key=fam[:,DOMAINS].toarray()>0
 assert key.sum(0).tolist()==[306,215,112,57,56,45]
 pairs=(fam@fam.T).toarray()>0
 return key,pairs
def opportunity():
 real,ids=references();key,related=controls();data=bank()
 x=data['signed'];rows=[];domains=[]
 for tag,p in sorted(real.items()):
  slots=position(p,ids)
  allowed=(slots[:,[0]]>=0)&(slots[:,1:]>=0)
  siblings=related[p[:,[0]],p[:,1:]]
  core=key[p[:,[0]]]&key[p[:,1:]]
  family=core.any(2)
  m=metrics(data,p)
  y=labels(data,p);n=data['n'];pos=n>0
  g=gain(y,n)
  assert np.allclose(g[:,0],metrics(data,swap(p,np.ones(len(p),'i4')))['map10']-m['map10'])
  assert np.allclose(g[:,8],metrics(data,swap(p,np.full(len(p),9,'i4')))['map10']-m['map10'])
  win=(y[:,0]>0);hit=(y>0).any(1)
  def profile(scope,mask,admit):
   q=mask&pos;wrong=(~win)&q
   best=np.maximum(0.,np.where(admit,g,-np.inf).max(1))
   add=(best>0)&q
   take0=np.where(admit,g,-np.inf).argmax(1)+1
   j=np.where(best>0,take0,0)
   delta=metrics(data,swap(p,j))['map10']-m['map10']
   np.testing.assert_allclose(best,delta,atol=1.e-12)
   assert not np.any(add&win)
   return dict(name=tag,scope=scope,positive=q.sum(),hit1=win[q].mean()if q.any()else None,
     missed=wrong.sum(),no_hit=(wrong&~hit).sum(),with_hit=(wrong&hit).sum(),
     recoverable=add.sum(),fraction=float(add.sum()/max(1,wrong.sum())),first_available=(q&allowed.any(1)).sum(),
     all_slots=(q&allowed.all(1)).sum(),original=m['map10'][q].mean()if q.any()else None,added=float(best[q].sum()),
     conditional_lift=best[q].mean()if q.any()else None,pooled_lift=best[q].sum()/18164.,
     errors_to_weak=(wrong&(y[:,0]<0)).sum(),errors_unreported=(wrong&(y[:,0]==0)).sum())
  for scope,mask in (('later',pos),('distant',data['sim']<.5),('novel',data['sim']<.35),
                    ('multiple',n>1),('single',n==1),('sparse',(x[:,data['sparse']]>0).any(1))):
   for suffix,admit in (('any',np.ones_like(allowed)),('matched',allowed),('related',allowed&siblings),
                        ('major',allowed&family),('runner_up',allowed&(np.arange(9)[None,:]==0))):
    rows.append(profile(scope+'_'+suffix,mask,admit))
  for i,tag0 in enumerate(DOMAINS):domains.append(profile(str(tag0),key[p[:,0],i],allowed&core[:,:,i]))
 files=[table('winner_opportunity',rows),table('winner_domains',domains)]
 done('winner_ceiling',files,prior=OLD,source=sha(Path(__file__)),note='Original development label-based diagnostic ceiling. Includes the one neutral alias subsequently excluded by the training and replay masks.')
 for r in rows:
  if r['name']=='observed__enter'and r['scope']in ('later_matched','later_any','later_related','later_major','distant_matched','novel_matched','later_runner_up'):
   print(*[r[k]for k in ('scope','positive','missed','with_hit','recoverable','fraction','added','pooled_lift')])
if __name__=='__main__':opportunity()
