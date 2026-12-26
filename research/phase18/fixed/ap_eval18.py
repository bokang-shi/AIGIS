"""Paired delivery and diagnostic checks for role and coactivity credit."""
from bench import *
from ap_credit18 import reconstruct,deploy
from mapdp18 import tests,HAVE_ACCEL
import argparse
def assemble(seedlist):
 first=np.zeros(N,'i1');ids=np.full((N,12),-1,'i2');scores={};files={}
 for k in range(4):
  for seed in seedlist:
   stem=f'apcredit_{k}_{seed}';p=OUT/'roles'/(stem+'.npz')
   spec=json.loads((REPORT/(stem+'.json')).read_text())
   assert sha(p)==spec['files'][p.name]and spec['signature']['code']==sha(HERE/'ap_models18.py')
   files[stem]=spec['files'][p.name]
   z=read(p);q=z.pop('q');c=z.pop('ids')
   if seed==seedlist[0]:ids[q]=c
   else:assert np.array_equal(ids[q],c)
   first[q]+=1
   for key,v in z.items():
    if key not in scores:scores[key]=np.zeros((N,v.shape[1]),'f')
    scores[key][q]+=v/len(seedlist)
 assert (first==len(seedlist)).all()and np.all(ids>=0)
 return ids,scores,files
def weak_input(ids):
 old=read(OUT/'scores.npz','ids','weak')
 v=old['ids'];match=ids[:,:,None]==v[:,None,:]
 assert np.all(match.sum(2)==1)
 return expit(take(old['weak'],match.argmax(2)))
def hit2(a,old,x,key,name):
 multiple=a['n']>=2
 weaka=labels(a,x[:,:2]);weakb=labels(a,old[:,:2])
 both=(weaka>0).all(1);ref=(weakb>0).all(1)
 result=dict(model=key,reference=name,multiple=int(multiple.sum()),all_queries=len(x),
  both=int(both.sum()),ref_both=int(ref.sum()),gained=int((both&~ref).sum()),lost=int((~both&ref).sum()),
  rate=float(both[multiple].mean()))
 for tag,current,previous,eligible in [('both',both,ref,multiple),
  ('two_active',(weaka>0).sum(1),(weakb>0).sum(1),a['n']>0),
  ('two_weak',(weaka<0).sum(1),(weakb<0).sum(1),a['nw']>0)]:
  delta=current.astype('i4')-previous.astype('i4')
  avg,low,high=ci(delta[eligible],a['groups'][eligible],True)
  result.update({tag+'_delta':avg,tag+'_low':low,tag+'_high':high})
 return result
def pre_delivery(a):
 prefix='coactivity_base_lite_chem_2_controls'
 z=read(OUT/'capture_orders.npz','capture_all_raw')['capture_all_raw']
 left,right=np.triu_indices(10,1)
 probs={k:np.zeros((N,len(left)),'f')for k in ['factored','marginal','conditional','exposure','any_response','registered','panel_no_rank']}
 for k in range(4):
  for seed in [53731,110047]:
   label=f'controlpair_{k}_{seed}';p=OUT/'duels'/(label+'.npz')
   stamp=json.loads((REPORT/(label+'.json')).read_text());assert sha(p)==stamp['files'][p.name]
   raw=read(p);q=raw['q'];assert np.array_equal(raw['ids'],z[q])
   for key in probs:probs[key][q]+=.5*raw[key]
 observed=(labels(a,z)>0).sum(1)>=2
 pre=[]
 for key,v in probs.items():
  j=v.argmax(1);pos=np.arange(N)
  pick=np.column_stack([z[pos,left[j]],z[pos,right[j]]])
  r=hit2(a,z,pick,key,'pre_exchange_priority')
  r['possible']=int(observed.sum())
  r['eligible_rate']=r['both']/r['possible']
  pre.append(r)
 return pre
def assess(seedlist,smoke,extended):
 if smoke:tests();return
 if not HAVE_ACCEL:log('using NumPy exact recurrence')
 ids,scores,files=assemble(seedlist)
 models=reconstruct(scores)
 risk=weak_input(ids)
 outputs={};stamp=time.time()
 for tag,rank in deploy(ids,models,risk,extended):
  if not extended:assert np.array_equal(np.sort(rank,axis=1),np.sort(ids[:,:10],axis=1))
  outputs[tag]=rank.astype('i2')
  if len(outputs)%6==0:log('predicted',len(outputs),'seconds',round(time.time()-stamp,2))
 prefix='ap_credit_'+str(len(seedlist))+('_expanded'if extended else '')
 path=OUT/(prefix+'_orders.npz');put(path,**outputs)
 log('sealed',len(outputs),round(time.time()-stamp,2))
 a=bank();p=bank(True);ref=a['rank_review']
 validate(ids,a['ok'])
 assert np.array_equal(ids[:,:10],ref)
 assert (a['orig'][:,:,None]==ids[:,None,:]).any(2).all()
 rows=[];joint=[];contrast=[];subgroups=[];accrual=[]
 for name,x in dict(incumbent=a['orig'],review=ref,**outputs).items():
  rows.append(row(p,name,pooled_later(p,x),scope='pooled_later_only'))
  r=row(a,name,x,ref,scope='later',refname='review')
  r['first_changed']=int((x[:,0]!=ref[:,0]).sum())
  r['pair_changed']=int((np.sort(x[:,:2],1)!=np.sort(ref[:,:2],1)).any(1).sum())
  contrast.append(r)
  joint.append(hit2(a,ref,x,name,'review'))
  joint.append(hit2(a,a['orig'],x,name,'incumbent'))
  if name in ('adjusted_prior70_1','legacy_prior70_1','adjusted_open0','adjusted_wide72_1','adjusted_wide42_4_risk','adjusted_duo1','legacy_duo1'):
   for tag,subset in [('multi',a['n']>=2),('single',a['n']==1),('novel35',a['sim']<.35),('novel50',a['sim']<.5),
    ('mixed',(a['n']>0)&(a['nw']>0)),('sparse',(a['signed'][:,a['sparse']]>0).any(1))]:
    subgroups.append(row(a,name,x,ref,scope=tag,mask=subset,refname='review'))
 i,j=np.triu_indices(ids.shape[1],1)
 y=labels(a,ids)>0
 for key,r in models.items():
  true_unit=y/a['n'].clip(1)[:,None]
  true_pair=(y[:,i]&y[:,j])/a['n'].clip(1)[:,None]
  for source,actual,estimated in [('unit',true_unit,r.unit),('pair',true_pair,r.pair[:,i,j])]:
   accrual.append(dict(model=key,source=source,ideal=float(actual.sum()),estimated=float(estimated.sum()),
    ratio=float(estimated.sum()/actual.sum()),mean_squared_error=float(((estimated-actual)**2).mean())))
 pre=pre_delivery(a)
 tables=[('metrics',rows),('comparison',contrast),('concurrent',joint),('subgroups',subgroups),('mass',accrual),('pre_exchange',pre)]
 out=[path]+[table(prefix+'_'+k,w)for k,w in tables]
 done(prefix,out,source={p.name:sha(p)for p in [HERE/'mapdp18.py',HERE/'ap_credit18.py',HERE/'ap_eval18.py']},
  inputs=files,seeds=seedlist,accelerated=HAVE_ACCEL)
 for field in ('map10','active','choice'):
  for r in sorted(rows,key=lambda u:-u[field])[:4]:log(field,r['name'],round(r['map10'],7),r['active'],r['weak'],round(r['choice'],6))
 for r in sorted([u for u in joint if u['reference']=='review'],key=lambda x:-x['both'])[:5]:
  log('top-two',r['model'],r['both'],r['both_delta'],r['both_low'],r['both_high'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,choices=[1,2],default=2)
 p.add_argument('--smoke',action='store_true');p.add_argument('--narrow',action='store_true')
 a=p.parse_args();assess((53731,110047)[:a.seeds],a.smoke,not a.narrow)

