"""Separate admission from reordering for the measured-sign hypothesis.

The admission function is query-local and can be used with any two valid
orderings on the same axis. The two arms either reproduce exactly the
proposed set at existing slots or protect the incumbent's first five.
"""
from intercept_read18 import *
from rank_functions18 import area_influence,ci_delta
from intercept_assess18 import TRANSFER
FAMILY=('anchor','all','rotate','balance')
ROUTES=('native_new_sign','native_new_report','native_new_joint','role_new_sign')
def membership(current,suggested,protect=5):
 x=np.asarray(current);y=np.asarray(suggested)
 if x.ndim==1:return membership(x[None],y[None],protect)[0]
 assert x.shape==y.shape and x.ndim==2 and x.shape[1]==10
 assert 0<=protect<=10 and x.dtype.kind in 'iu'and y.dtype.kind in 'iu'
 assert np.all(np.diff(np.sort(x,axis=1),axis=1)>0)
 assert np.all(np.diff(np.sort(y,axis=1),axis=1)>0)
 common=x[:,:,None]==y[:,None,:]
 lose=~common.any(2);new=~common.any(1)
 np.testing.assert_array_equal(lose.sum(1),new.sum(1))
 lose[:,:protect]=False
 changes=lose.sum(1)
 select=new&(new.cumsum(1)<=changes[:,None])
 assert np.all(select.sum(1)==changes)
 output=x.copy()
 output[lose]=y[select]
 np.testing.assert_array_equal(x[:,:protect],output[:,:protect])
 assert np.all(np.diff(np.sort(output,axis=1),axis=1)>0)
 if not protect:np.testing.assert_array_equal(np.sort(output,axis=1),np.sort(y,axis=1))
 return output
def sealed():
 m=metadata();ref=references()[0];lead=ref[BASE]
 source=json.loads((REPORT/'intercept_transfer.json').read_text())
 assert source['prior']==OLD
 assert source['files'][TRANSFER.name]==sha(TRANSFER)
 selected={key+'__'+v for key in FAMILY for v in ROUTES if key!='anchor'or v!='role_new_sign'}
 maps=read(TRANSFER,*sorted(selected))
 actions={}
 for arm,y in maps.items():
  np.testing.assert_array_equal(y[~m['safe']],lead[~m['safe']])
  for protect,label in [(0,'slots'),(5,'tail')]:
   name=arm+'__'+label;actions[name]=membership(lead,y,protect)
   q=[2,73,8,11,2,12]
   np.testing.assert_array_equal(membership(lead[q],y[q],protect),actions[name][q])
   for i in q:
    expected=lead[i].copy()
    entering=[t for t in y[i]if t not in lead[i]]
    for j in range(protect,10):
     if expected[j]not in y[i]:expected[j]=entering.pop(0)
    np.testing.assert_array_equal(expected,actions[name][i])
 return m,ref,maps,actions
def test():
 m,ref,maps,actions=sealed()
 for name,pin in BENCH_HASH.items():assert sha(BANK/name)==pin
 a=bank();p=bank(True)
 base=ref[BASE]
 baseline=pooled_later(p,base)
 assert abs(metrics(p,baseline)['map10'][p['n']>0].mean()-.7577923104863856)<1.e-12
 controls={name:pooled_later(p,ref[name])for name in ('observed__balanced','observed__screen')}
 controls['review']=p['rank_review'];controls['adapt_views']=p['orig']
 full={k:pooled_later(p,v)for k,v in actions.items()}
 independence(p,full,baseline)
 summaries=[];paired=[];selection=[];cohorts=[]
 masks={'eligible':m['safe'],'distant':m['safe']&(a['sim']<.5),'mixed':m['safe']&(a['n']>0)&(a['nw']>0),
    **{f'fold{k}':m['safe']&(m['fold']==k)for k in range(4)}}
 for name,v in full.items():
  key,method=name.rsplit('__',1)
  r=row(p,name,v,baseline,'pooled',None,BASE);r.update(order_digest=digest(v))
  summaries.append(r)
  if method=='tail':assert r['hit1_delta']==0.
  if method=='slots':
   rt=row(p,name,v,pooled_later(p,maps[key]),'pooled',None,key)
   assert not any(rt[j+'_'+k]for j in ('active','weak')for k in ('added','lost'))
   paired.append(rt)
  if name.startswith(('all__native_new_sign','balance__native_new_sign','all__role_new_sign')):
   for label,x in controls.items():selection.append(row(p,name,v,x,'pooled',None,label))
   for label,mask in masks.items():cohorts.append(row(a,name,actions[name],base,label,mask,BASE))
   log(name,*[round(float(r[key]),7)for key in ('map10','map10_delta','map10_low','map10_high','active','weak')])
 tests=sensitivity(p,full,baseline)
 paths=[table('intercept_membership_'+label,data)for label,data in [('pooled',summaries),('separate',paired),('controls',selection),('groups',cohorts),('sensitivity',tests)]]
 done('intercept_membership',paths,source=sha(Path(__file__)),transfers=sha(REPORT/'intercept_transfer.json'),
   archive=OLD,packet=BENCH_HASH,peak=reserve(),scope='Exploratory separation of admission from ordering after observing the risk trade-off. All memberships use intact development rankings.')
if __name__=='__main__':test()
