"""Read established signed endpoints after verifying all three time locks."""
from paths18 import *
from threadpoolctl import threadpool_limits
from scipy.stats import t as student,rankdata
HOME=Path(__file__).resolve().parent
sys.path[:0]=[str(HOME.parent/k)for k in ('rolling','residual')]
import assessment18 as prior
import report18 as sensitivity
from read18 import sample,range0
DEST=HOME/'results'
ROOT=R/'period'
def score():
 days=prior.WINDOWS[1:]
 keys={};bank={};binary=[];comparisons=[];metrics=[];effects=[];roles=[];bytarget=[];precision=[]
 for day in days:
  tag='period_issued_'+day
  p=verified(tag)
  assert p['day']==day and p['plan']==sha(HOME/'PLAN.md')and p['code']['run18.py']==sha(HOME/'run18.py')
  assert len(p['models'])==5
  for k,h in p['models'].items():
   name='period_fit_'+day+'_'+k
   assert sha(J/(name+'.json'))==h
   b=verified(name);assert b['code']==p['code']and b['pins']==p['pins']
  for k,h in p['pins'].items():assert sha(J/(k+'.json'))==h
  keys[day]=sha(J/(tag+'.json'))
 for day in days:
  z=read(ROOT/day/'issued.npz');scores=read(ROOT/day/'conditional.npz')
  x,_,group,q,t,y,targets,record=prior.population(day)
  base=read(prior.P/day/'issued.npz','test','known')
  assert np.array_equal(z.pop('test'),base['test']) and np.array_equal(z.pop('reference'),x['challenger'])
  veto=z.pop('veto');ids=z.pop('targets')
  available=ids[q]==t[:,None]
  addr=available.argmax(1)
  valid=available.any(1)&~veto[q]
  registered=base['known'][t]
  supported=np.bincount(q[~registered],minlength=len(group))==0
  for scope,filter0 in [('established',supported[q]),('all',np.ones_like(valid)),('older_target',registered),('unfamiliar',~registered)]:
   mask=valid&filter0
   label=(y[mask]>0).astype('i4')
   if not len(label)or len(np.unique(label))<2:continue
   g=group[q[mask]];u=t[mask];info={}
   if min(len(np.unique(g)),len(np.unique(u)))<=1:continue
   for k,a in scores.items():
    pred=a[q[mask],addr[mask]]
    au,iv=sensitivity.influence(label,pred);info[k]=au,iv,pred
    risk=sensitivity.groupsci(iv,g,u)
    local=[]
    for protein in np.unique(u):
     w=protein==u
     if label[w].min()==label[w].max():continue
     partial=sensitivity.auc(label[w],pred[w])
     bytarget.append(dict(day=day,scope=scope,arm=k,protein=protein,n=w.sum(),yes=label[w].sum(),auc=partial))
     local.append(partial)
    binary.append(dict(day=day,scope=scope,arm=k,n=len(u),queries=len(np.unique(q[mask])),active=label.sum(),
       weak=(1-label).sum(),auc=au,brier=((label-pred)**2).mean(),mixed_targets=len(local),
       target_mean=np.mean(local)if local else None,**risk))
   for arm in ('early','full'):
    a,i,p=info[arm]
    for k,(b,h,r)in info.items():
     if arm==k:continue
     risk=sensitivity.groupsci(i-h,g,u)
     bound=student.ppf(.975,min(risk['chem'],risk['proteins'])-1)*risk['se_conservative']
     comparisons.append(dict(day=day,scope=scope,arm=arm,against=k,delta=a-b,low=a-b-bound,high=a-b+bound,
      brier=np.mean((p-label)**2-(r-label)**2),**risk))
     if scope=='established'and arm=='early'and k=='expected':
      normalized=np.unique(g,return_inverse=True)[1].ravel()+len(precision)*1000000
      precision.append((len(u),a,b,i-h,normalized,u))
  orders=dict(original=x['reference'],reference=x['challenger'],**z)
  n=len(group);count=np.bincount(q[y==1],minlength=n)
  bank[day]=(np.unique(group,return_inverse=True)[1].ravel(),count,{})
  def pos(a):return np.where(a[q]==t[:,None],np.arange(1,11),11).min(1)
  old=pos(x['challenger'])
  for k,a in orders.items():
   assert a.shape==(n,10)and a.min()>=0 and a.max()<20429 and np.all(np.diff(np.sort(a,1),axis=1)>0)
   if k!='original':
    assert np.array_equal(a[veto],x['challenger'][veto])
    assert np.array_equal(a[~base['known'][x['challenger']]],x['challenger'][~base['known'][x['challenger']]])
   met=prior.metrics(q,t,y,n,count,a)
   pp=pos(a)
   met.update(active_in=np.bincount(q[(y>0)&(pp<=10)&(old>10)],minlength=n),active_out=np.bincount(q[(y>0)&(pp>10)&(old<=10)],minlength=n),
    weak_in=np.bincount(q[(y<0)&(pp<=10)&(old>10)],minlength=n),weak_out=np.bincount(q[(y<0)&(pp>10)&(old<=10)],minlength=n))
   bank[day][2][k]=met
   for role,m in targets.items():
    roles.append(dict(day=day,method=k,group=role,active=((y>0)&m).sum(),weak=((y<0)&m).sum(),
     active_at10=((y>0)&m&(pp<=10)).sum(),weak_at10=((y<0)&m&(pp<=10)).sum(),
     active_at1=((y>0)&m&(pp==1)).sum(),weak_at1=((y<0)&m&(pp==1)).sum()))
  stamp(day,n,int(valid.sum()))
 assert len(precision)==3
 size=sum(v[0]for v in precision)
 d=sum(n*(a-b)for n,a,b,*_ in precision)/size
 risk=sensitivity.groupsci(np.concatenate([v[3]*v[0]/size for v in precision]),np.concatenate([v[4]for v in precision]),
                            np.concatenate([v[5]for v in precision]))
 bound=student.ppf(.975,min(risk['chem'],risk['proteins'])-1)*risk['se_conservative']
 comparisons.append(dict(day='weighted',scope='established',arm='early',against='expected',delta=d,low=d-bound,high=d+bound,**risk))
 names=list(bank[days[0]][2])
 for day in [*days,'pooled']:
  select=[day]if day!='pooled'else days
  groups=np.concatenate([bank[k][0]+i*1000000 for i,k in enumerate(select)])
  counts=np.concatenate([bank[k][1]for k in select]);positive=counts>0
  n=len(counts);allq=np.ones(n,bool)
  cp=sample(groups,positive);ca=sample(groups,allq)
  def get(name):
   return {key:np.concatenate([bank[k][2][name][key]for k in select])for key in bank[days[0]][2][name]}
  desired={k:get(k)for k in names}
  for k,m in desired.items():
   row=dict(day=day,method=k,n=n,positive=positive.sum(),active1=int(m['hit1'].sum()))
   for ep,x in m.items():row[ep]=x[positive].mean()if ep in ('map10','recall10','hit1','hit10')else int(x.sum())
   metrics.append(row)
   others=['reference','original']
   if k.startswith('early__')or k.startswith('full__'):
    arm=k.split('__')[1];others+=['expected__'+arm,'swapped__'+arm,'frequency__'+arm]
   for ref in others:
    if ref==k:continue
    obj=dict(day=day,method=k,against=ref)
    for ep in ['map10','hit1','recall10','active','weak','weak1']:
     mask,index,scale=(positive,cp,1.)if ep in ('map10','hit1','recall10')else(allq,ca,n)
     b=(m[ep]-desired[ref][ep])[mask]
     obj.update(zip((ep,ep+'_low',ep+'_high'),range0(b,index,scale)))
     if ep=='map10':
      ind=index[0];delta=(b.sum()-np.bincount(ind,weights=b))/(len(b)-np.bincount(ind))
      obj.update(omit_min=delta.min(),omit_max=delta.max(),groups=len(delta))
    effects.append(obj)
 keys0=dict(discrimination=binary,contrasts=comparisons,metrics=metrics,paired=effects,roles=roles,targets=bytarget)
 for k,v in keys0.items():table(DEST/(k+'.tsv'),v)
 write(DEST/'receipt.json',dict(locks=keys,plan=sha(HOME/'PLAN.md'),code=sha(Path(__file__)),prior=sha(Path(prior.__file__)),
    sensitivity=sha(Path(sensitivity.__file__)),tables={k:sha(DEST/(k+'.tsv'))for k in keys0}))
if __name__=='__main__':
 with threadpool_limits(1):score()
