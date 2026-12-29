"""Full original-deployment score and order checks, grouped development only.

Fresh study and receptor features score a fixed native slate without reading
the archival predictions. Compare only once these new logits, analytical
posteriors and corrections are complete. The molecular, shape, historical
and donor engines are held at earlier matched out-of-fold values.
"""
from spatial_stack18 import *
import observation_pack18 as pack
import observation_service18 as live
import observed_replay18 as old
import calendar_order18 as calendar
import winner_axis18 as chosen
from features import nested_source
from types import SimpleNamespace
def identity():
 f=pack.CARD;proof=json.loads(f.read_text())
 assert proof['role']==live.SIGNATURE and proof['models']==8 and not proof['queries']
 assert proof['source']==sha(HERE/'observation_pack18.py')and proof['code']==live.sources()
 assert proof['reference']==sha(pack.SOURCE)==pack.PIN
 root=pack.HOME;manifest=proof['files']['service.json']
 spec=live.open_model(root,manifest)
 for file,digest0 in spec['files'].items():assert digest0==proof['files'][file]==sha(root/file)
 assert proof['runtime']==spec['engine']and proof['proof']==spec['source']
 return manifest
def fresh(k,manifest,r,q):
 rec=pack.certificates(k,r);cfg=rec['registration']
 folder=nested_source(6+k,k)
 entry=next(u for u in cfg['native']if u['receiver']==k)
 assert entry['sha']==sha(folder)and entry['index']==6+k and entry['exclusions']==[k]
 feature=read(folder,'query','ids','x','names')
 np.testing.assert_array_equal(feature['query'],q)
 ids=feature['ids'];x=feature['x'].transpose(1,2,0)
 n=len(ids);assert x.shape==(n,72,204)
 model=live.Response(pack.HOME,receipt=manifest,fold=k,threads=THREADS)
 assert feature['names'].tolist()==model.native
 blocks=[model.scored(ids[j:j+96],x[j:j+96])for j in range(0,n,96)]
 value=np.concatenate([z.signal for z in blocks])
 raw={name:np.concatenate([z.logits[name]for z in blocks])for name in live.ARMS}
 post={name:np.concatenate([z.marginals[name]for z in blocks])for name in live.ARMS}
 del blocks;gc.collect()
 for pos in (np.array([n-1,6,10,0,173,6,3]),np.array([5])):
  columns={name:v[pos]for name,v in zip(model.native,feature['x'],strict=True)}
  again=model.slate(SimpleNamespace(ids=ids[pos],field=columns.__getitem__))
  np.testing.assert_array_equal(again.signal,value[pos])
  for arm in live.ARMS:
   np.testing.assert_array_equal(again.marginals[arm],post[arm][pos])
   np.testing.assert_array_equal(again.logits[arm],raw[arm][pos])
 del model,x,feature;gc.collect()
 # Independent numerical comparison against the earlier full assignment
 # and shortlist program. No labels enter either output.
 f=OUT/'observed'/f'fit_{k}.npz'
 assert sha(f)==rec['files'][f.name]
 frozen=read(f,'q','ids','counts',*live.ARMS)
 np.testing.assert_array_equal(frozen['q'],q);np.testing.assert_array_equal(frozen['ids'],ids)
 np.testing.assert_array_equal(frozen['counts'],cfg['counts'])
 valid=int((ids>=0).sum());logits=0;marginals=0
 for name in live.ARMS:
  np.testing.assert_array_equal(raw[name],frozen[name])
  logits+=valid*2
  original=pack.inference.moments(frozen[name],ids,frozen['counts'])['post']
  np.testing.assert_array_equal(post[name],original)
  marginals+=valid*3
 summary=dict(queries=n,values=valid,logits=logits,posteriors=marginals,nonzero=int(np.count_nonzero(value)),
    native=digest(ids),addresses=digest(q),signals=digest(value),singleton=True,reordered=True,
    fit_signature=rec['signature'],changed_logits=0,changed_posteriors=0)
 return ids,value,raw,post,summary
def check():
 assert ON_CX3
 start=time.time();manifest=identity()
 source=json.loads(pack.SOURCE.read_text())
 assert source['predecessor']==old.CALENDAR and source['leader']==old.ORDER
 assert source['code']=={key:sha(HERE/(key+'.py'))for key in source['code']}
 fixed0,base,pin=references();target=old.leader(pin)
 a,z,blind,archive,d=setup();spatial=registration('spatial',a)
 result=np.empty((N,10),'i2');clock=np.empty_like(result);signals=np.empty((N,72),'f');notes={}
 for k in range(4):
  q=np.flatnonzero(a['fold']==k)
  ids,delta,raw,p,proof=fresh(k,manifest,source,q)
  np.testing.assert_array_equal(ids,z['ids'][q]);signals[q]=delta
  geom,one=verify_fold(spatial,k,a,z,q);hist,two=calendar.load_pair(k,a,z,q)
  assert [one,*two]==source['folds'][str(k)][:3]
  e,pre,v=evidence_stage(q,k,z,a,archive,d)
  shape=agreement(geom,'combined',spatial['mask'][q],ids)['agreement']
  state,entry,order=retained(v,archive[0][q],shape)
  np.testing.assert_array_equal(through(state,pre,e,entry,order)[1],base['combined__ordering'][q])
  add=agreement(hist,'distilled',np.ones(len(q),bool),ids)['agreement']
  order+=.28*add;clock[q]=through(state,pre,e,entry,order)[1]
  updated=dict(state,challenge=state['challenge']+.14*delta)
  result[q]=through(updated,pre,e,entry+.36*delta,order+.26*delta)[1]
  prior=dict(old.rerank(ids,p['point_graph'],p['point'],entry,order,state,pre,e,clock[q]))
  np.testing.assert_array_equal(result[q],prior['cautious'])
  proof['changed_rankings']=int((result[q]!=clock[q]).any(1).sum())
  notes[str(k)]=proof
  log('verified original fold',k,proof)
  del geom,hist,p,raw,e,pre,v;gc.collect()
 reference=chosen.OBSERVED
 assert sha(reference)==chosen.OLD['observed']==source['files'][reference.name]
 goals=read(reference,*[chosen.LEADERS['observed']+tag for tag in MEMORY])
 donor,channel,ranking=memory(a);orders={};stats=[];p=bank(True)
 for tag,rule in MEMORY.items():
  c0=exchange(a,donor,channel,ranking,clock,rule)
  np.testing.assert_array_equal(c0,target[tag])
  x=exchange(a,donor,channel,ranking,result,rule)
  np.testing.assert_array_equal(x,goals[chosen.LEADERS['observed']+tag])
  orders[tag]=x
  for name,prior in [('legacy',a['orig']),('review',a['rank_review']),('historical',c0)]:
   stats.append(row(p,tag,pooled_later(p,x),pooled_later(p,prior),'pooled',refname=name))
 out=OUT/'observed/service'
 f=compressed(out/'validated.npz',signal=signals,previous=clock,corrected=result,**orders)
 done('observation_verify',[f,table('observation_verify_metrics',stats)],queries=N,service=sha(pack.CARD),package=manifest,
     report=sha(pack.SOURCE),target=sha(reference),orders=fingerprint(orders),predictions=3*N,slots=3*N*10,changed=0,
     fold=notes,proof=pin,source=sha(Path(__file__)),calendar=old.CALENDAR,seconds=time.time()-start,
     scope='Fresh study/protein correction and challenge to memory. Archived historical and underlying molecular signals. All three grouped development orders checked exactly against the earlier report.')
 log('validated personal study module',manifest)
if __name__=='__main__':check()
