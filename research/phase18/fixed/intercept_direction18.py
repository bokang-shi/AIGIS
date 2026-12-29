"""Post-hoc falsification test of the registered protein residual directions.

Reversing a previously weak estimate is a diagnostic. No adjustment is a
replacement candidate here. A positive score statistic means that a small
positive step in the fitted direction would increase held log likelihood.
"""
from intercept_read18 import *
from scipy.special import expit
def mirror():
 meta=metadata();base=references()[0][BASE];orders={};pins={};forecast={};valid=meta['safe']
 ids=np.full((N,CUT),-1,'i2')
 count=np.zeros(N,'i4')
 for k in range(4):
  d,pins[str(k)]=check(k,meta)
  q=d['q'];count[q]+=1;ids[q]=d['ids'];current=base[q]
  frame=d['forecast']
  for scheme in ('entity','equal','shared'):
   offset=rule.project(d,scheme)
   rev=rule.correction(frame,-offset)
   info=forecast.setdefault(scheme,{'nuisance':np.zeros((3,N,CUT),'d'),'shift':np.zeros((3,N,CUT),'d'),
      'groups':np.zeros((2,N,CUT),'i4')})
   info['nuisance'][:,q]=frame;info['shift'][:,q]=offset
   info['groups'][:,q]=d['groups'][:2,d['target']]
   for task in ('factor','mass','sign','report'):
    g,delta=rev[task];correction=rule.posterior_order(d['ids'],current,g,delta,False)
    lead=scheme+'__reverse_'+task
    if lead not in orders:orders[lead]=base.copy()
    orders[lead][q]=correction
    if task not in ('mass','factor'):continue
    name=scheme+'__reverse_entry_'+task
    if name not in orders:orders[name]=base.copy()
    orders[name][q]=rule.posterior_order(d['ids'],current,g,delta,True)
 assert np.array_equal(count==1,valid)
 return meta,base,ids,orders,pins,forecast
def read_direction():
 meta,base,ids,orders,pins,forecast=mirror()
 for name,v in BENCH_HASH.items():assert sha(BANK/name)==v
 a=bank();p=bank(True)
 q=np.flatnonzero(meta['safe']);n=a['n'][q].clip(1);ii=np.broadcast_to(q[:,None],ids[q].shape)
 candidates=ids[q];sign=a['signed'][ii,candidates]
 full={k:pooled_later(p,v)for k,v in orders.items()}
 baseline=pooled_later(p,base)
 shifts=[];risk=[]
 def difference(v,mask):
  d,lo,hi=ci(v[mask],a['groups'][ii[mask]])
  return d,lo,hi
 for scheme,record in forecast.items():
  for j,task in enumerate(rule.LABELS):
   prior=record['nuisance'][j,q];delta=record['shift'][j,q]
   observed=(sign!=0)if task=='sign'else np.ones(sign.shape,bool)
   truth={'report':(sign!=0).astype('d'),'sign':(sign>0).astype('d'),'mass':(sign>0)/n[:,None]}[task]
   predicted=expit(prior)
   gradient=(truth-predicted)*delta
   curvature=predicted*(1.-predicted)*delta**2
   groups=record['groups'][int(task=='sign'),q]
   for label,mask in [('all',np.ones_like(observed)),('zero measured groups',record['groups'][1,q]==0),
                      ('one measured group',record['groups'][1,q]==1),
                      ('two to four measured groups',(record['groups'][1,q]>=2)&(record['groups'][1,q]<5)),
                      ('at least five measured groups',record['groups'][1,q]>=5)]:
    use=mask&observed
    if not np.any(use):continue
    g,l,h=difference(gradient,use)
    influence=np.bincount(candidates[use],weights=gradient[use],minlength=TGT)
    total=np.bincount(candidates[use],minlength=TGT)
    positives=(influence>1.e-12).sum();negatives=(influence< -1.e-12).sum()
    score=dict(scheme=scheme,goal=task,scope=label,events=int(use.sum()),mixtures=int((groups[use]>0).sum()),
     proteins=int((total>0).sum()),positive=int(positives),negative=int(negatives),slope=g,low=l,high=h,
     removed_five=float((influence.sum()-influence[np.argsort(-np.abs(influence))[:5]].sum())/use.sum()),
     curvature=float(curvature[use].mean()))
    for side,factor in [('forward',1.),('reversed',-1.)]:
     likelihood=truth*factor*delta-np.logaddexp(0.,prior+factor*delta)+np.logaddexp(0.,prior)
     value,lo,hi=difference(likelihood,use)
     score[side]=value;score[side+'_low']=lo;score[side+'_high']=hi
    shifts.append(score)
 for name,ranking in full.items():
  d=row(p,name,ranking,baseline,'pooled',None,BASE)
  d['sha256']=digest(ranking);risk.append(d)
  if name.startswith('entity'):log(name,round(d['map10'],6),round(d['map10_delta'],6),int(d['active_delta']),int(d['weak_delta']))
 sensitivity0=sensitivity(p,full,baseline)
 output=[table('intercept_mirror',risk),table('intercept_direction',shifts),table('intercept_mirror_sensitivity',sensitivity0)]
 done('intercept_direction',output,analysis=sha(Path(__file__)),primary=sha(REPORT/'intercept_read.json'),
       controls=pins,peak=reserve(),scope='Falsification after seeing calibration failures. No model promotion.')
if __name__=='__main__':read_direction()
