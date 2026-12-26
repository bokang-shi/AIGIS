"""Full-rank replay of source-translated scores on original development only.

An exact reconstruction of the previous calendar ordering is required prior
to exposing any pairwise comparison. Each additional nomination is competed
in the same admission, ordering, challenge, review and memory operations.
"""
from spatial_stack18 import *
import calendar_order18 as calendar,observed_replay18 as controls
import translation_nested18 as study
import translation_attach18 as att
AUG='translation_integration'
GATES=('ordering','ratings','wider','newonly')
SCORE_TAGS=('triage','ordered','selective')
def verify(k,a,ref,q,base,z):
 file=REPORT/f'translation_nested_{k}.json'
 r=json.loads(file.read_text());cfg=r['configuration']
 assert study.fit.config_key(cfg)==r['signature']
 assert tuple(cfg['methods'])==study.MODES and tuple(cfg['heads'])==JOBS
 assert cfg['bank']==sha(BANK/'bank_later.npz')and cfg['outer']==k and cfg['held_labels']==0
 assert cfg['held_groups']==digest(np.unique(a['groups'][q].astype('i8')))
 assert cfg['train_groups']==digest(np.unique(a['groups'][a['fold']!=k].astype('i8')))
 assert cfg['reference']==sha(REPORT/f'series_bridge_calendar_{k}.json')
 assert cfg['native']==json.loads((REPORT/f'series_bridge_calendar_{k}.json').read_text())['configuration']['native']
 assert cfg['code']=={n:sha(HERE/(n+'.py'))for n in study.SOURCES}
 assert cfg['staging']==sha(att.TRACE)and cfg['parameters']==dict(common=99,native=72,new=128)
 rev=z['reverse'][:,k]
 ids=np.where(rev>=0,take(z['packed'],rev),-1).astype('i2')
 full,address=study.map_ids(z,ids,k,a['ok'])
 assert digest(full)==cfg['nominees']and digest(address)==cfg['nested']
 np.testing.assert_array_equal(ids[q],base['ids']);np.testing.assert_array_equal(ids[q],ref)
 for name in study.MODES:
  for task in JOBS:
   for suffix in ('.txt','.json'):
    path=study.FITS/'nested'/str(k)/(name+'_'+task+suffix)
    assert sha(path)==r['files'][path.name]
 out=study.P/f'nested_{k}.npz';assert sha(out)==r['files'][out.name]
 packet=read(out);np.testing.assert_array_equal(packet['ids'],full[q]);np.testing.assert_array_equal(packet['q'],q)
 assert tuple(packet['heads'])==JOBS
 return packet,sha(file)
def policies(view,head,base,left,right,state,e,pre):
 native=view[:,:72]
 d=deltas(native,available(head),available(base))
 correction=d['agreement'];rating=.31*correction
 scores=evidence(head)
 for name in SCORE_TAGS:yield name,best(view,scores[name])
 # Native changes precede any widened-slate processing. New pairs have
 # zero pairwise dose correction, exactly as in solve_extended.
 yield 'ordering',through(state,pre,e,left,right+.28*correction)[1]
 hh=dict(state,challenge=state['challenge']+.12*correction)
 yield 'ratings',through(hh,pre,e,left+rating,right+.16*correction)[1]
 for adjust in (False,True):
  j=left+rating if adjust else left
  y=right+.16*correction if adjust else right
  c=hh['challenge']if adjust else state['challenge']
  admission=extend(j,scores['selective'],view,.94,.45,3.5)
  ordering=extend(y,scores['selective'],view,.81,.45,3.)
  challenge=extend(c,scores['selective'],view,.71,.60,2.6)
  _,out=solve_extended(view,pre[0][1],e,admission,ordering,challenge)
  yield 'wider'if adjust else'newonly',out
def compose(a,z,archive,d,reference,base,extra):
 primary=registration('spatial',a)
 by_fold={};ordered={};direct={};sign={};root=np.empty((N,10),'i2')
 for k in range(4):
  q=np.flatnonzero(a['fold']==k);native=z['ids'][q]
  old,first=verify_fold(primary,k,a,z,q);calendar_data,second=calendar.load_pair(k,a,z,q)
  evidence0,third=verify(k,a,native,q,calendar_data,extra)
  by_fold[str(k)]=[first,*second,third]
  e,pre,v=evidence_stage(q,k,z,a,archive,d)
  spatial=agreement(old,'combined',primary['mask'][q],v['ids'])
  state,left,right=retained(v,archive[0][q],spatial['agreement'])
  np.testing.assert_array_equal(through(state,pre,e,left,right)[1],reference[q])
  history=agreement(calendar_data,'distilled',np.ones(len(q),bool),native)
  right+=.28*history['agreement']
  root[q]=through(state,pre,e,left,right)[1]
  gold=predict(calendar_data,'distilled')
  def put0(bucket,name,value):
   if name not in bucket:bucket[name]=np.empty((N,*value.shape[1:]),value.dtype)
   bucket[name][q]=value
  put0(sign,'baseline',gold['conditional'])
  put0(sign,'native',v['conditional'])
  for name in study.MODES:
   phase=predict(evidence0,name)
   assert np.isfinite(evidence0[name]).all()
   put0(sign,name,phase['conditional'])
   for tag,order in policies(evidence0['ids'],phase,gold,left,right,state,e,pre):
    validate(order,a['ok'])
    put0(direct if tag in SCORE_TAGS else ordered,name+'__'+tag,order)
  log('assessed new assignments',k,len(ordered),len(direct))
  del evidence0,old,calendar_data;gc.collect()
 mem,source,rank=memory(a)
 final={}
 for policy,rule in MEMORY.items():
  np.testing.assert_array_equal(exchange(a,mem,source,rank,root,rule),base[policy])
  for name,orig in ordered.items():
   out=exchange(a,mem,source,rank,orig,rule)
   np.testing.assert_array_equal(out[:,:5],orig[:,:5])
   final[name+'__'+policy]=out
 return final,ordered,direct,sign,mem,by_fold
def judge(a,z,fixed,control,final,before,direct,sign,mem,proposals):
 archive=bank(True);whole=np.ones(ALL,bool);later=np.arange(ALL)<N
 sub={'later':later,'distant':later&(archive['sim']<.5),'strictly_novel':later&(archive['sim']<.35),
  'multiple':later&(archive['n']>=2),'mixed':later&(archive['nw']>0)&(archive['n']>0),
  'sparse':later&((archive['signed'][:,archive['sparse']]>0).any(1)),
  'kinase':later&((archive['signed'][:,archive['family']=='Kinase']>0).any(1)),
  **{f'fold{k}':later&(archive['fold']==k)for k in range(4)}}
 ref={'calendar':control['enter'],'balanced':control['balanced'],'screen':control['screen'],
      'precalendar':fixed['combined__enter'],'review':a['rank_review'],'adapt_views':a['orig']}
 bench0={k:metrics(archive,pooled_later(archive,x))for k,x in ref.items()}
 assert abs(bench0['calendar']['map10'][archive['n']>0].mean()-.757449920413691)<1.e-13
 results={k:metrics(archive,pooled_later(archive,x))for k,x in final.items()}
 summary=[];subgroups=[];effects=[];supply=[];signs=[];standalone=[];contrasts=[]
 # Small one-byte bit fields identify overlapping and genuinely novel slots.
 roles=np.zeros((N,TGT),dtype='u1')
 for field,ids in [(1,z['ids']),(2,mem),(4,proposals['extra'])]:
  q,j=np.where(ids>=0);roles[q,ids[q,j]]|=field
 for name,metric in results.items():
  mode,gate,rule=name.split('__')
  for ref0 in ['calendar','precalendar','review','adapt_views']+([rule]if rule!='enter'else[]):
   summary.append(difference(archive,metric,bench0[ref0],name,ref0,whole,'pooled'))
  for alt,base in study.TESTS:
   if alt!=mode:continue
   target=base+'__'+gate+'__'+rule
   effects.append(difference(archive,metric,results[target],name,target,whole,'pooled'))
  if gate=='wider':
   target=mode+'__ratings__'+rule
   effects.append(difference(archive,metric,results[target],name,target,whole,'pooled'))
  if rule=='enter':
   for scope,mask in sub.items():subgroups.append(difference(archive,metric,bench0['calendar'],name,'calendar',mask,scope))
  for step,ranking in [('integrated',final[name]),('before_memory',before[mode+'__'+gate])]:
   if step=='before_memory'and rule!='enter':continue
   membership=take(roles,ranking);signed=labels(a,ranking)
   novel=membership==4
   beyond=((membership&1)==0)&((membership&4)==4)
   supply.append(dict(policy=name,stage=step,novel_to_memory_and_native=novel.sum(),unseen_queries=novel.any(1).sum(),
     active=(signed[novel]>0).sum(),weak=(signed[novel]<0).sum(),broader=beyond.sum(),broader_active=(signed[beyond]>0).sum(),
     broader_weak=(signed[beyond]<0).sum(),new_to_first=novel[:,0].sum()))
 primary=z['ids'];rev=proposals['reverse'][np.arange(N),a['fold']]
 np.testing.assert_array_equal(primary,np.where(rev>=0,take(proposals['packed'],rev),-1))
 other=proposals['extra'].copy()
 for start in range(0,N,512):
  sl=slice(start,start+512);local=other[sl]
  local[(local[:,:,None]==primary[sl,None,:]).any(2)]=-1
 full=np.column_stack((primary,other));validate(full,a['ok'],pad=True)
 for key,flag in [('native',np.arange(full.shape[1])<72),('expanded',np.arange(full.shape[1])>=72)]:
  q,j=np.where((labels(a,full)!=0)&flag[None,:]);target=full[q,j]
  y=a['signed'][q,target]>0
  more=study.TESTS+([(k,'baseline')for k in study.MODES]if key=='native'else[])
  scores={k:v[q,j]for k,v in sign.items()if key=='native'or k in study.MODES}
  signs.extend(compare_predictions(scores,more,y,q,target,a['groups'],key))
 bare={name:metrics(a,v)for name,v in direct.items()};baseline=metrics(a,a['orig'])
 for name,m in bare.items():
  method,policy=name.split('__')
  standalone.append(difference(a,m,baseline,name,'adapt_views',np.ones(N,bool),'later'))
  for arm,compare in study.TESTS:
   if arm==method:
    ref=compare+'__'+policy
    contrasts.append(difference(a,m,bare[ref],name,ref,np.ones(N,bool),'later'))
 return dict(summary=summary,control=effects,groups=subgroups,supply=supply,signs=signs,direct=standalone,contrast=contrasts,
  sensitivity=sensitivity(a,final,control['enter']))
def run():
 assert ON_CX3
 start=time.time()
 fixed,original,pin=references();base=controls.leader(pin)
 a,z,blind,archive,d=setup()
 service=json.loads(att.TRACE.read_text())
 assert service['source']==sha(HERE/'translation_attach18.py')and service['held_labels']==0
 assert sha(att.ALLCAND)==service['files'][att.ALLCAND.name]
 proposals=read(att.ALLCAND)
 final,before,direct,sign,mem,proofs=compose(a,z,archive,d,original['combined__ordering'],base,proposals)
 assert len(final)==len(study.MODES)*len(GATES)*len(MEMORY)
 assert len(direct)==len(study.MODES)*len(SCORE_TAGS)
 files=[compressed(study.P/(name+'.npz'),**v)for name,v in [('orders',final),('stage',before),('direct',direct),('sign',sign)]]
 tables=judge(a,z,fixed,base,final,before,direct,sign,mem,proposals)
 extra=('calendar_order18','spatial_stack18','observed_replay18','translation_replay18','translation_nested18')
 done(AUG,files+[table(AUG+'_'+k,v)for k,v in tables.items()],predecessor=controls.CALENDAR,leader=controls.ORDER,
   attachment=sha(att.TRACE),proof=pin,folds=proofs,orders=fingerprint(final),direct=fingerprint(direct),
   code={v:sha(HERE/(v+'.py'))for v in FILES+extra},total=len(final),standalone=len(direct),seconds=time.time()-start,
   scope='Grouped historical development. Earlier cohort fixed. The 128 new nominations use no outer folds. Interval estimates exploratory.')
 log('source leader',max((r for r in tables['summary']if r['reference']=='calendar'),key=lambda r:r['map10']))
if __name__=='__main__':run()
