"""Calibrate GP donor evidence in the retained Independent Prediction pipeline.

All older numeric outputs are reconstructed first. Nested GP training
addresses and sample selections are rechecked before any score is used.
Shared proposed targets hold the extra ranking opportunity constant
across scoring variants, whereas residual_raw18 ranks the whole axis.
"""
from spatial_stack18 import *
import residual_nested18 as study
import residual_fit18 as gp
import residual_verify18 as guard
import winner_axis18 as axis
import observation_service18 as response
import observed_replay18 as prior
import calendar_order18 as calendar
from translation_replay18 import policies,GATES,SCORE_TAGS
PIN='86062d3663d504845d520ad240e19003e3f287bebc6c0e57028a63f5b763f5d9'
AUG='residual_integration'
def sealed(k,a,q,z,meta):
 payload,packet,stamp=guard.replay(k,meta['data'],meta['address'],meta['history'])
 np.testing.assert_array_equal(q,np.flatnonzero(meta['data']['fold']==k))
 d=study.prior.load_native(k)
 np.testing.assert_array_equal(d['ids'][q],z['ids'][q])
 np.testing.assert_array_equal(d['ids'],payload['ids'][:,:gp.HOLD])
 batch=study.sample(d,payload)
 card=study.note(k)
 report=json.loads(card.read_text());history=sha(REPORT/f'series_bridge_calendar_{k}.json')
 cfg=study.header(k,payload,d,batch,history,stamp)
 assert cfg==report['configuration']and report['signature']==gp.stamp(cfg)
 for arm in study.ARMS:
  for task in JOBS:
   for suffix in ('.txt','.json'):
    path=study.BASE/str(k)/(arm+'_'+task+suffix)
    assert sha(path)==report['files'][path.name]
 f=study.result(k);assert sha(f)==report['files'][f.name]
 fresh=read(f)
 np.testing.assert_array_equal(fresh['ids'],payload['ids'][q])
 np.testing.assert_array_equal(fresh['query'],q)
 np.testing.assert_array_equal(fresh['molecular_mask'],payload['present'][q])
 assert tuple(fresh['heads'])==JOBS
 meta['extra'][q]=fresh['ids'][:,gp.HOLD:]
 return fresh,stamp,sha(card)
def agreed(view,score,base,entry,order,state,e,pre):
 ids=view[:,:gp.HOLD]
 def relative(head):
  y=transform({k:v[:,:gp.HOLD]for k,v in head.items()})
  return y
 new=relative(score);old=relative(base)
 signals=deltas(ids,new,old)
 rank=signals['agreement'];risk=signals['weak']
 # Sign-aligned evidence may adjust review as well as ordering. Opposed
 # signals leave the archived case exactly unaltered.
 update=np.where(rank*risk>=0.,.70*rank+.30*risk,0.)
 update=np.where((rank!=0)&(ids>=0),update,0.).astype('f')
 local=dict(state,challenge=state['challenge']+.17*update)
 return through(local,pre,e,entry+.39*update,order+.32*update)[1]
def variants(view,score,base,entry,order,state,e,pre):
 yield from policies(view,score,base,entry,order,state,e,pre)
 yield 'agreement',agreed(view,score,base,entry,order,state,e,pre)
def prepare(a,z,archive,d,start,meta):
 assert sha(REPORT/'observed_replay.json')==PIN
 expected=json.loads((REPORT/'observed_replay.json').read_text())
 branch=registration('spatial',a)
 probes={};earlier=np.empty((N,10),'i2');ranks=np.empty_like(earlier)
 complete={};bare={};confidence={};logits={}
 hard=np.zeros(N,bool);margin=np.zeros(N,'f')
 for k in range(4):
  q=np.flatnonzero(a['fold']==k);ids=z['ids'][q]
  previous,t1=verify_fold(branch,k,a,z,q)
  history,t2=calendar.load_pair(k,a,z,q)
  old,t3=prior.load(k,a,q,ids,meta)
  assert expected['folds'][str(k)]==[t1,*t2,t3]
  fresh,t4,t5=sealed(k,a,q,z,meta)
  probes[str(k)]=[t1,*t2,t3,t4,t5]
  e,pre,v=evidence_stage(q,k,z,a,archive,d)
  spatial=agreement(previous,'combined',branch['mask'][q],ids)
  state,entry,order=retained(v,archive[0][q],spatial['agreement'])
  np.testing.assert_array_equal(through(state,pre,e,entry,order)[1],start[q])
  order+=.28*agreement(history,'distilled',np.ones(len(q),bool),ids)['agreement']
  earlier[q]=through(state,pre,e,entry,order)[1]
  post={name:prior.mixture.moments(old[name],ids,old['counts'])['post']for name in response.ARMS}
  shift=response.correction(ids,post['point_graph'],post['point'])
  state=dict(state,challenge=state['challenge']+.14*shift)
  entry+=.36*shift;order+=.26*shift
  ranks[q]=through(state,pre,e,entry,order)[1]
  # Confidence is pre-dose evidence for the eventual first target
  # against every originally nominated competitor, independent of labels.
  same=ids==ranks[q,:1]
  allowed=(ids>=0)&~same
  gap=np.where(same,order,-1.e6).max(1)-np.where(allowed,order,-1.e6).max(1)
  margin[q]=gap;hard[q]=(gap>=1.)&same.any(1)
  missing=~meta['present'][q]
  base=predict(fresh,'density');oldscore=predict(history,'distilled')
  for key in JOBS:base[key][missing,:72]=oldscore[key][missing]
  def write(bucket,key,val):
   if key not in bucket:bucket[key]=np.empty((N,*val.shape[1:]),val.dtype)
   bucket[key][q]=val
  for arm in study.ARMS:
   assert np.isfinite(fresh[arm]).all()and not fresh[arm][missing].any()
   score=predict(fresh,arm)
   for key in JOBS:score[key][missing,:72]=oldscore[key][missing]
   write(confidence,arm,score['conditional'])
   write(logits,arm,evidence(score)['selective'][:,:72])
   for label,x in variants(fresh['ids'],score,base,entry,order,state,e,pre):
    if label in SCORE_TAGS:x[missing]=ranks[q][missing]
    else:
     np.testing.assert_array_equal(x[missing],ranks[q][missing])
     if arm=='density'and label in ('ordering','ratings'):np.testing.assert_array_equal(x,ranks[q])
    validate(x,a['ok'])
    write(bare if label in SCORE_TAGS else complete,arm+'__'+label,x)
  del previous,history,old,fresh,post,e,pre;gc.collect()
  log('installed GP corrections',k,len(complete),len(bare))
 references0,ids=axis.references();np.testing.assert_array_equal(ids,z['ids'])
 mem,origin,raw=memory(a)
 results={};controls={}
 for key,rule in MEMORY.items():
  np.testing.assert_array_equal(exchange(a,mem,origin,raw,earlier,rule),references0['calendar__'+key])
  primary=exchange(a,mem,origin,raw,ranks,rule);controls[key]=primary
  np.testing.assert_array_equal(primary,references0['observed__'+key])
  for name,proposal in complete.items():
   out=exchange(a,mem,origin,raw,proposal,rule)
   np.testing.assert_array_equal(out[:,:5],proposal[:,:5])
   np.testing.assert_array_equal(out[~meta['present']],primary[~meta['present']])
   results[name+'__'+key]=out
 return controls,results,complete,bare,confidence,logits,probes,hard,margin,mem
def anchor(a,ids,control,logits,available,hard,family):
 mapping=axis.position(control,ids)
 valid=(mapping[:,[0]]>=0)&(mapping[:,1:]>=0)&available[:,None]
 signed=labels(a,control)
 lead=signed[:,[0]]>0;active=signed[:,1:]>0
 disputed=(lead!=active)&valid
 parent=family[control[:,[0]],control[:,1:]]
 scopes={'all':disputed,'related':disputed&parent,'confident':disputed&hard[:,None],
  'distant':disputed&(a['sim'][:,None]<.5),'strict_novel':disputed&(a['sim'][:,None]<.35),
  'kinase':disputed&(a['family'][control[:,0]]=='Kinase')[:,None],
  'measured':disputed&(signed[:,[0]]!=0)&(signed[:,1:]!=0)}
 out=[]
 trials={k:take(v,mapping)for k,v in logits.items()}
 for scope,mask in scopes.items():
  q,j=np.where(mask);trend=2.*active[q,j]-1.
  if not len(q):continue
  rank={k:.5+.5*np.sign((v[q,j+1]-v[q,0])*trend)for k,v in trials.items()}
  for left,right in study.TESTS:
   for task,sel in [('all',np.ones(len(q),bool)),('rescue',trend>0),('protect',trend<0)]:
    if not sel.any():continue
    l,r=rank[left][sel],rank[right][sel]
    delta,lo,hi=ci(l-r,a['groups'][q[sel]])
    out.append(dict(method=left,reference=right,scope=scope,task=task,queries=np.unique(q[sel]).size,pairs=len(l),
       rate=l.mean(),control=r.mean(),delta=delta,low=lo,high=hi,corrected=(l>r).sum(),broken=(l<r).sum()))
 return out
def assess(a,z,meta,controls,orders,before,direct,sign,logits,hard,mem):
 prior0=controls['enter'];available=meta['present']
 family=axis.controls()[1]
 related=family[prior0[:,[0]],prior0[:,1:]].any(1)
 base=metrics(a,prior0)
 scopes={'all':np.ones(N,bool),'available':available,'distant':a['sim']<.5,'strict_novel':a['sim']<.35,
   'kinase':(a['signed'][:,a['family']=='Kinase']>0).any(1),'multiple':a['n']>1,'related':related,
   'sparse':(a['signed'][:,a['sparse']]>0).any(1),'confident':hard,'confident_distant':hard&(a['sim']<.5),
   'hard_recovery':(base['hit1']==0)&(a['n']>0),'original_first':base['hit1']>0,
   **{f'fold{k}':a['fold']==k for k in range(4)}}
 p=bank(True);all0=np.ones(ALL,bool)
 choices,ids=axis.references();np.testing.assert_array_equal(z['ids'],ids)
 masters={'observed':prior0,'balanced':controls['balanced'],'screen':controls['screen'],'calendar':choices['calendar__enter'],
           'adapt_views':a['orig'],'review':a['rank_review']}
 matched={k:metrics(p,pooled_later(p,v))for k,v in masters.items()}
 assert abs(matched['observed']['map10'][p['n']>0].mean()-.7577923104863856)<1.e-12
 legal={name:metrics(p,pooled_later(p,x))for name,x in orders.items()}
 summary=[];tests=[];groups=[];switches=[];sub=[];supply=[]
 roles=np.zeros((N,TGT),'u1')
 for bit,cand in ((1,ids),(2,mem),(4,meta['extra'])):
  q,j=np.where(cand>=0);roles[q,cand[q,j]]|=bit
 for name,metric in legal.items():
  arm,gate,key=name.split('__')
  for ref in ('observed','review','adapt_views','calendar')+((key,)if key!='enter'else()):
   summary.append(difference(p,metric,matched[ref],name,ref,all0,'pooled'))
  for u,v in study.TESTS:
   if u!=arm:continue
   ref=v+'__'+gate+'__'+key
   tests.append(difference(p,metric,legal[ref],name,ref,all0,'pooled'))
  if gate=='wider':
   ref=arm+'__ratings__'+key
   tests.append(difference(p,metric,legal[ref],name,ref,all0,'pooled'))
  x=orders[name];lab=labels(a,x);new=take(roles,x)==4
  supply.append(dict(policy=name,novel=new.sum(),new_active=(lab[new]>0).sum(),new_weak=(lab[new]<0).sum(),
     queries=new.any(1).sum(),new_first=new[:,0].sum(),changed_from_memory=(x!=before[arm+'__'+gate]).any(1).sum()))
  if key!='enter':continue
  actual=metrics(a,x)
  gain=(actual['hit1']>0)&(base['hit1']==0);loss=(actual['hit1']==0)&(base['hit1']>0)
  new_first=x[:,0]!=prior0[:,0]
  for label,mask in scopes.items():
   positive=mask&(a['n']>0)
   if label not in ('original_first','hard_recovery'):
    groups.append(difference(a,actual,base,name,'observed',mask,label))
   switches.append(dict(policy=name,scope=label,queries=mask.sum(),positive=positive.sum(),first_changed=(new_first&mask).sum(),
    recovered=(gain&mask).sum(),lost=(loss&mask).sum(),recoverable=((base['hit1']==0)&positive).sum(),
    share=(gain&mask).sum()/max(1,int(((gain|loss)&mask).sum())),weak_starts=int(actual['weak1'][mask].sum()),
    weak_baseline=int(base['weak1'][mask].sum()),AP_change=float((actual['map10']-base['map10'])[positive].sum())))
  if arm in ('full','corrected','conditioned','gaussian'):
   control=dict(full='placebo',corrected='reassigned',conditioned='permuted',gaussian='local')[arm]
   target=control+'__'+gate+'__enter'
   comp=metrics(a,orders[target])
   for label in ('distant','strict_novel','multiple','kinase','related','confident','confident_distant'):
    sub.append(difference(a,actual,comp,name,target,scopes[label],label))
 standalone=[];contrasts=[];signals=[]
 native=metrics(a,a['orig']);raw={k:metrics(a,v)for k,v in direct.items()}
 for name,m in raw.items():
  arm,policy=name.split('__')
  standalone.append(difference(a,m,native,name,'adapt_views',scopes['all'],'later'))
  for u,v in study.TESTS:
   if u==arm:
    control=v+'__'+policy
    contrasts.append(difference(a,m,raw[control],name,control,scopes['all'],'later'))
 extras=meta['extra'].copy()
 for start in range(0,N,512):
  sl=slice(start,start+512);local=extras[sl]
  local[(local[:,:,None]==ids[sl,None,:]).any(2)]=-1
 full=np.column_stack((ids,extras))
 validate(full,a['ok'],pad=True);label=labels(a,full)
 for name,mask in [('native',np.arange(full.shape[1])<72),('added',np.arange(full.shape[1])>=72)]:
  q,j=np.where((label!=0)&available[:,None]&mask[None,:]);t=full[q,j];y=label[q,j]>0
  pred={key:v[q,j]for key,v in sign.items()}
  signals.extend(compare_predictions(pred,study.TESTS,y,q,t,a['groups'],name))
 return dict(summary=summary,control=tests,groups=groups,switches=switches,supply=supply,signs=signals,
     direct=standalone,contrast=contrasts,subgroup=sub,challenge=anchor(a,ids,prior0,logits,available,hard,family),
     sensitivity=sensitivity(a,orders,prior0))
def run():
 assert ON_CX3
 t=time.time();fixed,original,pin=references()
 a,z,blind,archive,d=setup()
 data,address,history=gp.retrieve()
 meta=dict(data=data,address=address,history=history,present=data['allowed'],packed=address['packed'],
           reverse=address['reverse'],extra=np.full((N,gp.WIDTH),-1,'i2'))
 result=prepare(a,z,archive,d,original['combined__ordering'],meta)
 observed,final,before,independent,sign,raw,pins,hard,margin,mem=result
 assert len(final)==len(study.ARMS)*(len(GATES)+1)*len(MEMORY)and len(independent)==len(study.ARMS)*len(SCORE_TAGS)
 files=[compressed(gp.HOME/(tag+'.npz'),**scores)for tag,scores in
    [('orders',final),('expanded',before),('direct',independent),('conditionals',sign),('margins',dict(hard=hard,order_margin=margin,**raw))]]
 tables=assess(a,z,meta,observed,final,before,independent,sign,raw,hard,mem)
 more=('observed_replay18','observation_service18','calendar_order18','spatial_stack18','residual_fit18','residual_verify18',
  'residual_bank18','residual_nested18','residual_replay18','translation_replay18','winner_axis18')
 done(AUG,files+[table(AUG+'_'+k,v)for k,v in tables.items()],predecessor=PIN,leader=axis.OLD['observed'],proof=pin,
    attachment=sha(gp.TRACE),folds=pins,orders=fingerprint(final),direct=fingerprint(independent),
    code={k:sha(HERE/(k+'.py'))for k in FILES+more},total=len(final),standalone=len(independent),seconds=time.time()-t,
    scope='Historical grouped development. GP receiver and outer exclusions verified. Equal expanded opportunities across calibrators. Reassigned residuals test ordering conditional on those opportunities. High confidence is a pre-dose margin of 1 over every other original nominee.')
 log('strongest residual',max((v for v in tables['summary']if v['reference']=='observed'),key=lambda r:r['map10']))
if __name__=='__main__':run()
