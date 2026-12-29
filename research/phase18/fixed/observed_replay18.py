"""Exact count-prior inference, grouped direct readout and integrated replay.

No query's observed counts are required at prediction time. The explicit
training prior refers to eligible nominee reports rather than the true
unknown biological panel. The posterior AP optimization is exact only for
this fitted law and the 12 shortlisted nominees. Scored AP always uses all
recorded active targets, including those absent from the 72 candidates.
"""
from spatial_stack18 import *
import calendar_order18 as calendar
import observed_ap18 as mixture
import observed_train18 as fitting
import observed_sets18 as cost
from scipy.special import logit
NOTE='observed_replay'
PRED=OUT/'observed'
CALENDAR='b80eea397a37a6b107fe357d8ead1a85d65b45d083c218491fb13fdac3f346c0'
ORDER='7af31e4bf274501523b64be081671ef2ddcc664a60bd1257db9e8bd165a33570'
TOP='distilled__ordering__'
GATES=('joint','exchange','cautious')
HEADS=('mass','posterior','ap','direct')
def leader(card):
 path=REMOTE/'calendar_spatial_stack.json'
 assert sha(path)==CALENDAR
 receipt=json.loads(path.read_text());assert receipt['proof']==card
 f=calendar.ROOT/'calendar_spatial_stack.npz'
 assert sha(f)==receipt['files'][f.name]
 base=read(f)
 assert fingerprint(base)==receipt['orders']==ORDER and len(base)==30
 return {tag:base[TOP+tag]for tag in MEMORY}
def load(k,a,q,ids,addr):
 f=REMOTE/(fitting.STEM+str(k)+'.json')
 rec=json.loads(f.read_text());spec=rec['registration']
 assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()==rec['signature']
 assert spec['outer']==k and spec['role']=='original_only'and not spec['held_labels']
 assert spec['bank']==sha(BANK/'bank_later.npz')
 assert spec['code']=={n:sha(HERE/(n+'.py'))for n in fitting.CODE}
 assert spec['compiler']['code']==sha(cost.CPP)
 assert spec['order']==list(fitting.ARMS)and spec['recipes']=={k:list(v)for k,v in fitting.ARMS.items()}
 assert spec['registration']==sha(fitting.panel.NOTE)and spec['prediction_queries']==len(q)
 assert spec['prior']==sha(REMOTE/f'series_bridge_calendar_{k}.json')
 assert spec['native']==json.loads((REMOTE/f'series_bridge_calendar_{k}.json').read_text())['configuration']['native']
 group=a['groups'].astype('i8')
 assert spec['donor_groups']==digest(np.unique(group[a['fold']!=k]))
 assert spec['held_groups']==digest(np.unique(group[q]))
 rev=addr['reverse'][:,k];full=np.where(rev>=0,take(addr['packed'],rev),-1)
 assert digest(full)==spec['ids']
 p=PRED/f'fit_{k}.npz'
 assert sha(p)==rec['files'][p.name]
 x=read(p)
 assert set(x)==set(fitting.ARMS)|{'q','ids','counts'}
 np.testing.assert_array_equal(x['q'],q);np.testing.assert_array_equal(x['ids'],ids)
 assert x['counts'].tolist()==spec['counts']
 assert x['counts'][:,2].sum()==spec['training_queries']
 for name in fitting.ARMS:
  assert x[name].shape==(*ids.shape,2)and np.isfinite(x[name]).all()
  for suffix in ('.json','.txt'):
   model=fitting.MODEL/str(k)/(name+suffix)
   assert rec['files'][model.name]==sha(model)
 return x,sha(f)
def infer(name,raw,ids,counts):
 independent=fitting.ARMS[name][2]in ('independent','active')
 out=mixture.moments(raw,ids,counts,independent=independent)
 test=np.array([1,len(ids)-2,0,len(ids)-1,1])
 again=mixture.moments(raw[test],ids[test],counts,independent=independent)
 for key in out:np.testing.assert_array_equal(out[key][test],again[key])
 if not independent:
  assert (out['post'][:,:,:2].sum(2)<=1.+1.e-9).all()
 posterior=out['post']
 active,weak,first=np.moveaxis(posterior,-1,0)
 orders=dict(mass=best(ids,first),posterior=best(ids,active),ap=take(ids,out['loc']),direct=best(ids,raw[:,:,0]))
 np.testing.assert_array_equal(orders['mass'],take(ids,out['short'][:,:10]))
 # For the control without exclusivity, this is the ratio of the two
 # predictive masses. It is not a probability of a unique report.
 odds=np.log(active.clip(min=1.e-12))-np.log(weak.clip(min=1.e-12))
 diff=out['utility'][:,1]-out['utility'][:,0]
 stats=dict(method=name,independent=independent,queries=len(raw),prior_rows=int(counts[:,2].sum()),
     prior_states=len(counts),conflicting=int(np.sum(active+weak>1.+1.e-8)),
     changed=int(np.any(orders['mass']!=orders['ap'],axis=1).sum()),
     changed_set=int(np.any(np.sort(orders['mass'],1)!=np.sort(orders['ap'],1),axis=1).sum()),
     max_objective_gain=float(diff.max()),mean_objective_gain=float(diff.mean()),min_objective_gain=float(diff.min()),
     above_1e6=int(np.sum(diff>1.e-6)),average_objective=float(out['utility'][:,1].mean()))
 return orders,posterior,odds.astype('f'),stats
def rerank(ids,new,prior,left,right,state,pre,e,old):
 # Probabilities are from the empirical report-count prior. Use log
 # differences to the same within-query cutoff, avoiding absolute
 # calibration across queries or folds. Only concordant mass and
 # native evidence corrections enter the guarded policy.
 def view(z):
  a,w,h=np.moveaxis(z,-1,0)
  return [ten_gap(ids,np.log(t.clip(min=1.e-9)))for t in (a,w,h,a+w)]
 xa,xw,xh,xr=view(new)
 ba,bw,bh,br=view(prior)
 gap=(.64*xh+.36*xa)
 native=ten_gap(ids,right)
 direct=(gap-native).clip(-2.,2.)
 diff=.62*(xh-bh)+.38*(xa-ba)
 agree=(diff*(xr-br)>0.)
 shift=np.where(agree,np.sign(diff)*np.minimum(np.abs(diff),np.abs(xr-br)),0.)
 weak=(xw-bw)
 confidence=np.sqrt(np.maximum(new[:,:,0]+new[:,:,1],0.).clip(max=1.))
 risk=confidence*((xa-ba)-weak).clip(-3.,3.)
 correction=np.where(shift*risk>=0.,shift+.35*risk,0.)
 measured=(.63*xa+.37*xr-ten_gap(ids,left)).clip(-2.,2.)
 for method,incr,a,b,c in [('joint',direct,0.,.23,0.),('exchange',direct,.27,.16,.09),
     ('cautious',correction,.36,.26,.14)]:
  signal=np.where(ids>=0,incr.clip(-2.8,2.8),0.).astype('f')
  extra=signal if method!='exchange'else np.where(ids>=0,measured,0.).astype('f')
  adjusted={**state,'challenge':state['challenge']+c*extra}
  x=through(adjusted,pre,e,left+a*extra,right+b*signal)[1]
  if method=='cautious'and not signal.any():np.testing.assert_array_equal(x,old)
  yield method,x
def assemble(a,z,archive,d,source,control):
 primary=registration('spatial',a)
 addr=read(MAP,'packed','reverse')
 choices={};signed={};direct={};signs={};original=np.empty((N,10),'i2')
 proxy=[];means=[]
 for k in range(4):
  q=np.flatnonzero(a['fold']==k);ids=z['ids'][q]
  spatial,first=verify_fold(primary,k,a,z,q);packet,second=calendar.load_pair(k,a,z,q)
  full,third=load(k,a,q,ids,addr)
  signed[str(k)]=[first,*second,third]
  e,pre,v=evidence_stage(q,k,z,a,archive,d)
  corr=agreement(spatial,'combined',primary['mask'][q],ids)
  state,left,right=retained(v,archive[0][q],corr['agreement'])
  np.testing.assert_array_equal(through(state,pre,e,left,right)[1],source[q])
  extra=agreement(packet,'distilled',np.ones(len(q),bool),ids)
  right+=.28*extra['agreement']
  original[q]=through(state,pre,e,left,right)[1]
  def insert(store,name,shape,value):
   if name not in store:store[name]=np.empty(shape,value.dtype)
   store[name][q]=value
  insert(signs,'calendar',(N,72),predict(packet,'distilled')['conditional'])
  insert(signs,'legacy',(N,72),v['conditional'])
  for name in fitting.ARMS:
   orders,post,odds,stats=infer(name,full[name],ids,full['counts'])
   proxy.append(dict(fold=k,**stats))
   for tag,x in orders.items():insert(direct,name+'__'+tag,(N,10),x)
   insert(signs,name,(N,72),odds)
   if name=='point':point=post
   for gate,x in rerank(ids,post,point,left,right,state,pre,e,original[q]):
    insert(choices,name+'__'+gate,(N,10),x)
  log('sealed posterior',k,len(choices),len(direct))
  del spatial,packet,full;gc.collect()
 np.testing.assert_array_equal(choices['point__cautious'],original)
 ordered={};mem,origin,raw=memory(a)
 for tag,rule in MEMORY.items():
  baseline=exchange(a,mem,origin,raw,original,rule)
  np.testing.assert_array_equal(baseline,control[tag])
  for key,order in choices.items():
   out=exchange(a,mem,origin,raw,order,rule)
   np.testing.assert_array_equal(out[:,:5],order[:,:5])
   ordered[key+'__'+tag]=out
 return ordered,signed,direct,signs,proxy

def assess(a,fixed,control,ordered,direct,signs,proxy):
 tests=list(fitting.TESTS)
 cases=labels(a,read(FROZEN/'scores.npz','ids')['ids'])
 ids=read(FROZEN/'scores.npz','ids')['ids']
 q,j=np.where(cases!=0);truth=cases[q,j]>0
 pairs=tests+[(v,'calendar')for v in fitting.ARMS]+[(v,'legacy')for v in fitting.ARMS]
 values=compare_predictions({k:v[q,j]for k,v in signs.items()},pairs,truth,q,ids[q,j],a['groups'],'nominees')
 p=bank(True);pooled=np.ones(ALL,bool);later=np.arange(ALL)<N
 sub={'later':later,'sparse':later&((p['signed'][:,p['sparse']]>0).any(1)),
      'distant':later&(p['sim']<.5),'mixed':later&(p['n']>0)&(p['nw']>0),
      'multi_active':later&(p['n']>=2),**{f'fold{k}':later&(p['fold']==k)for k in range(4)}}
 originals={'calendar':control['enter'],'precalendar':fixed['combined__enter'],'legacy':a['orig'],'review':a['rank_review'],
    'balanced':control['balanced'],'screen':control['screen']}
 earlier={k:metrics(p,pooled_later(p,v))for k,v in originals.items()}
 assert abs(earlier['calendar']['map10'][p['n']>0].mean()-.757449920413691)<1.e-13
 summary=[];changed=[];groups=[];standalone=[];internal=[]
 metrics0={k:metrics(p,pooled_later(p,u))for k,u in ordered.items()}
 for key,m in metrics0.items():
  method,gate,mode=key.split('__')
  for ref in ['calendar','legacy','review','precalendar']+([mode]if mode!='enter'else[]):
   summary.append(difference(p,m,earlier[ref],key,ref,pooled,'pooled'))
  if mode=='enter':
   for scope,mask in sub.items():groups.append(difference(p,m,earlier['calendar'],key,'calendar',mask,scope))
  for left,right in tests:
   if method!=left:continue
   ctrl='__'.join((right,gate,mode))
   changed.append(difference(p,m,metrics0[ctrl],key,ctrl,pooled,'pooled'))
 del metrics0;gc.collect()
 # Pure 72-slate decisions on the 18,324 eligible receiver queries only.
 # The recorded denominator includes active targets the slate omitted.
 bare={k:metrics(a,v)for k,v in direct.items()}
 check=metrics(a,a['orig'])
 for key,m in bare.items():
  method,mode=key.split('__')
  all0=np.ones(N,bool)
  standalone.append(difference(a,m,check,key,'legacy',all0,'later'))
  contrasts=[(r+'__'+mode)for left,r in tests if left==method]
  if mode=='ap':contrasts.extend(method+'__'+v for v in ('mass','direct','posterior'))
  for tag in contrasts:internal.append(difference(a,m,bare[tag],key,tag,all0,'later'))
 del bare;gc.collect()
 return dict(summary=summary,groups=groups,control=changed,direct=standalone,contrast=internal,
    signs=values,posterior=proxy,sensitivity=sensitivity(a,ordered,control['enter']))
def main():
 assert ON_CX3
 start=time.time();test=mixture.checks();native=mixture.library()[1]
 fixed,original,pin=references();control=leader(pin)
 a,z,blind,archive,d=setup()
 ordered,signed,direct,signs,proxy=assemble(a,z,archive,d,original['combined__ordering'],control)
 assert len(ordered)==len(fitting.ARMS)*len(GATES)*len(MEMORY)
 assert len(direct)==len(fitting.ARMS)*len(HEADS)
 root=PRED/'assessed'
 f0=compressed(root/'ordered.npz',**ordered);f1=compressed(root/'direct.npz',**direct)
 f2=compressed(root/'odds.npz',**signs)
 rows=assess(a,fixed,control,ordered,direct,signs,proxy)
 files=[f0,f1,f2]+[table(NOTE+'_'+k,v)for k,v in rows.items()]
 extra=('calendar_order18','spatial_stack18','observed_train18','observed_ap18','observed_replay18')
 done(NOTE,files,compiler=native,tests=test,predecessor=CALENDAR,leader=ORDER,proof=pin,folds=signed,
     direct=fingerprint(direct),ordered=fingerprint(ordered),code={v:sha(HERE/(v+'.py'))for v in FILES+extra},
     total=len(ordered),standalone=len(direct),seconds=time.time()-start,
     scope='Exploratory original grouped development. Historical chemistry only for supplemental priors. Earlier 3,532 unchanged. Posterior utility uses the empirical within-slate training count prior. Scored AP uses all measured positives. Randomization adjusts within this family.')
 log('posterior leader',max((r for r in rows['summary']if r['reference']=='calendar'),key=lambda x:x['map10']))
if __name__=='__main__':main()

