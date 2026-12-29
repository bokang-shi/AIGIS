"""Independent reconstruction and rank evaluation of receptor controls."""
from intercept_read18 import *
import prefix_data18 as input_data
import intercept_basis18 as basis
import intercept_transfer18 as transfers
from intercept_basis18 import ROUTES,TASKS
import io
TRANSFER=STORE/'intercept_actions.npz'
ROLES=('intercept_basis18','intercept_contrast18','intercept_registry18','intercept_fit18','intercept_core18',
       'prefix_data18','prefix_wire18')
def expressions(k,d,h,pins):
 card=REPORT/f'intercept_roles_{k}.json'
 path=STORE/f'intercept_roles_{k}.npz'
 report=json.loads(card.read_text());cfg=report['configuration']
 assert report['signature']==stamp(cfg)and report['files'][path.name]==sha(path)
 assert cfg['code']=={name:sha(HERE/(name+'.py'))for name in ROLES}
 assert cfg['arms']==list(ROUTES)and cfg['heads']==list(TASKS)
 assert cfg['penalty']==8. and cfg['verification']==sha(ROLE)
 assert cfg['reference']==sha(REPORT/f'intercept_{k}.json')and cfg['panel']==sha(REPORT/f'prefix_fit_{k}.json')
 assert cfg['episodes']==pins and cfg['roles']==h['pages'] and cfg['held_labels']==0
 assert cfg['keys']==h['columns']and cfg['values']==h['raw']and cfg['fold']==k
 te=~d['train'];test=np.flatnonzero(te)
 assert not d['total'][te].any()and not d['y'][te].any()
 assert cfg['train']==d['train'].sum()and cfg['held']==te.sum()
 bundle=read(path)
 assert set(bundle)==set(report['raw'])
 for key,v in bundle.items():assert digest(v)==report['raw'][key]and np.isfinite(v).all()
 for name in ('ids','q','target'):np.testing.assert_array_equal(d[name][te],bundle[name])
 for name in ('mean','sd'):np.testing.assert_array_equal(d[name],bundle[name])
 forecast={};notes={}
 for arm in ROUTES:
  check=report['models'][arm];w=bundle[arm]
  assert check['max_error']<1.e-8 and check['maximum_reference']<1.e-5 and check['held']==len(test)
  assert check['coefficient']==digest(w)and w.shape==(len(TASKS),check['width'])
  for key in TASKS:
   r=check['details'][key]
   assert r['steps']<41 and r['final']<=r['initial'] and r['decrement']<1.e-9
  outcome=basis.score(d['x'][te],h['columns'],arm,d['shuffle'][te],w)
  assert digest(basis.checked(outcome))==check['cpu'],(k,arm,'CPU all-row digest')
  np.testing.assert_allclose(outcome[:10],bundle['examples_'+arm],atol=1.e-8,rtol=1.e-10)
  ix=np.array([1,314,9,24,0,1,628]);pick=test[ix]
  repeated=basis.score(d['x'][pick],h['columns'],arm,d['shuffle'][pick],w)
  np.testing.assert_allclose(outcome[ix],repeated,atol=1.e-11,rtol=1.e-11)
  forecast[arm]=outcome
  notes[arm]=dict(all_rows=check['cpu'],max_example=float(np.max(np.abs(outcome[:10]-bundle['examples_'+arm]))),
    repeated=float(np.max(np.abs(outcome[ix]-repeated))))
 return forecast,dict(signature=sha(card),parity=notes)

def assemble(effects=True,first=False):
 meta=metadata();base=references()[0][BASE]
 assert sha(B/'scores.npz')==OLD['native']
 native=read(B/'scores.npz','ids','conditional','observed','active')
 u,x,pairs,pins=input_data.inputs();del u;gc.collect()
 assert np.array_equal(x['safe'],meta['safe'])and np.array_equal(x['groups'],meta['group'])
 ranking={};estimates={};references0={};notes={}
 check0=np.zeros(N,'i4');ids=np.full((N,CUT),-1,'i2');support=np.full((N,CUT),-1,'i4')
 for k in ([0]if first else range(4)):
  raw,h=input_data.prepare(k,x,pairs)
  te=~raw['train'];q=raw['q'][te];check0[q]+=1
  packet,_=check(k,meta)
  sub=packet['ids'];ids[q]=sub
  support[q]=packet['groups'][1,packet['target']]
  np.testing.assert_array_equal(sub,raw['ids'][te])
  predictions,notes[str(k)]=expressions(k,raw,h,pins)
  del raw,h
  np.testing.assert_allclose(packet['forecast'],predictions['all'][:,:,:3].transpose(2,0,1),atol=1.e-5,rtol=1.e-9)
  membership=sub[:,:,None]==native['ids'][q,None,:]
  assert np.all(membership.sum(2)==1)
  slot=membership.argmax(2)
  reference={k:take(native[v][q],slot).astype('d')for k,v in [('sign','conditional'),('report','observed'),('active','active')]}
  if effects:
   issued=transfers.ranked(sub,base[q],predictions,reference)
   choice=np.asarray([21,3,74,80,21,6])
   rerun=transfers.ranked(sub[choice],base[q[choice]],{a:z[choice]for a,z in predictions.items()},
                           {a:z[choice]for a,z in reference.items()})
   for label,v in issued.items():
    np.testing.assert_array_equal(rerun[label],v[choice])
    if label not in ranking:ranking[label]=base.copy()
    ranking[label][q]=v
   del issued,rerun
  else:
   for arm,v in predictions.items():
    if arm not in estimates:estimates[arm]=np.zeros((N,CUT,len(TASKS)),'d')
    estimates[arm][q]=v
   for field,v in reference.items():
    if field not in references0:references0[field]=np.zeros((N,CUT),'d')
    references0[field][q]=v
  del predictions,packet,reference
  gc.collect()
  log('replayed all contrast channels',k,len(q),'rows',reserve(),'GiB')
 if first:return
 assert np.array_equal(check0==1,meta['safe'])
 assert np.all(ids[meta['safe']]>=0)and np.all(support[meta['safe']]>=0)
 if effects:
  assert len(ranking)==77
  assert all(np.array_equal(v[~meta['safe']],base[~meta['safe']])for v in ranking.values())
  if TRANSFER.exists():
   previous=read(TRANSFER)
   for key,v in ranking.items():np.testing.assert_array_equal(previous[key],v)
  else:
   buf=io.BytesIO();np.savez_compressed(buf,**ranking)
   assert buf.tell()<21*2**20
   atomic(TRANSFER,lambda f:f.write(buf.getbuffer()))
   buf.close()
  return base,ranking,meta,notes
 return base,meta,ids,support,estimates,references0,notes

def rank_assess(first=False):
 args=assemble(first=first)
 if first:return
 base,ranking,meta,notes=args
 for name,pin in BENCH_HASH.items():assert sha(BANK/name)==pin
 a=bank();p=bank(True)
 baseline=pooled_later(p,base)
 assert abs(metrics(p,baseline)['map10'][p['n']>0].mean()-.7577923104863856)<1.e-12
 full={k:pooled_later(p,v)for k,v in ranking.items()}
 independence(p,full,baseline)
 all0=[];matched=[];subsets=[];cuts=[]
 valid=meta['safe']
 scopes={'later':valid,'distant':valid&(a['sim']<.5),'close':valid&(a['sim']>=.5),
   'weak_measured':valid&(a['nw']>0),'multiple':valid&(a['n']>1),
   **{f'fold{k}':valid&(a['fold']==k)for k in range(4)}}
 for name,v in full.items():
  arm,path=name.split('__')
  line=row(p,name,v,baseline,'pooled',None,BASE)
  if '_order_'in path:assert not any(line[tag+'_'+m]for tag in ('active','weak')for m in ('added','lost'))
  all0.append(line)
  if arm=='all':
   for control in ('rotate','anchor','balance'):
    pair=control+'__'+path
    if pair in full:matched.append(row(p,name,v,full[pair],'pooled',None,pair))
  if arm in ('ordinary','omission')and path in ('role_order_sign','role_order_joint'):
   for control in ('placebo','chemistry'):
    pair=control+'__'+path
    matched.append(row(p,name,v,full[pair],'pooled',None,pair))
  if arm=='all'and path in ('role_order_sign','role_order_joint','role_new_sign','role_new_joint','role_order_duel',
      'native_order_sign','native_new_sign','role_new_mass','role_new_choice'):
   for label,mask in scopes.items():subsets.append(row(a,name,ranking[name],base,label,mask,BASE))
  if 'direct'not in path:
   mask=scopes['distant']
   r=row(a,name,ranking[name],base,'distant',mask,BASE)
   # Ordinary subgroup decomposition only. No held outcomes enter policy.
   r['pooled_contribution']=float(r['map10_delta']*r['positive_queries']/18164)
   cuts.append(r)
 samples=sensitivity(p,full,baseline)
 tables=[table('intercept_transfer_'+key,items)for key,items in [('pooled',all0),('paired',matched),('groups',subsets),('distant',cuts),('sensitivity',samples)]]
 done('intercept_transfer',[TRANSFER,*tables],script=sha(Path(__file__)),roles=notes,prior=OLD,
   policy=sha(HERE/'intercept_transfer18.py'),signals=BENCH_HASH,primary=BASE,
   measured=len(all0),peak=reserve(),scope='Retrospective development, no production change. Low-similarity results use subgroup analysis only.')
 for d in sorted(all0,key=lambda r:-r['map10'])[:6]:
  log(d['name'],*[round(float(d[k]),7)for k in ('map10','map10_delta','map10_low','map10_high','active_delta','weak_delta')])
if __name__=='__main__':rank_assess('--first'in sys.argv)
