"""Check signed posterior assets and evaluate fixed role corrections."""
from intercept_registry18 import *
from winner_axis18 import references,OLD
from rank_functions18 import compare_predictions,independence,sensitivity,grouped_auc
import intercept_policy18 as rule
import sys,time
BASE='observed__enter'
SAVED=STORE/'posterior_decisions.npz'
FIT_SOURCE=('intercept_registry18','intercept_core18','intercept_fit18','prefix_data18','prefix_wire18')
def check(k,meta):
 p=STORE/f'intercept_{k}.npz';proof=REPORT/f'intercept_{k}.json'
 cert=json.loads(proof.read_text());cfg=cert['configuration']
 assert cert['hash']==stamp(cfg)and cert['files'][p.name]==sha(p)
 assert cfg['files']=={name:sha(HERE/(name+'.py'))for name in FIT_SOURCE}
 assert cfg['role']==sha(ROLE)and cfg['prefix']==sha(REPORT/f'prefix_fit_{k}.json')
 assert cfg['fold']==k and cfg['protocol']=='receptor-against-chemistry-1'
 assert tuple(cfg['schemes'])==rule.NAMES and tuple(cfg['outcomes'])==rule.LABELS
 assert cfg['controls']==24 and cfg['neighbors']==12 and cfg['glm_ridge']==8.
 d=read(p)
 assert set(d)==set(cert['values'])
 for key,v in d.items():
  assert digest(v)==cert['values'][key]and np.isfinite(v).all()
 q=d['q'];np.testing.assert_array_equal(q,np.flatnonzero((meta['fold']==k)&meta['safe']))
 panel=read(check_meta(PANEL),'slate'+str(k),'eligible')
 t=panel['slate'+str(k)][q,:CUT]
 np.testing.assert_array_equal(t,d['target'])
 np.testing.assert_array_equal(panel['eligible'][t],d['ids'])
 assert d['forecast'].shape==(3,len(q),CUT)
 assert d['posterior'].shape==d['spread'].shape==(3,5,T)
 assert d['shuffle'].shape==(24,T)
 assert 0<d['spread'].min()<=d['spread'].max()<=1.000001
 assert d['counts'].shape==d['groups'].shape==(4,T)
 assert d['counts'][0].sum()==cfg['training']*CUT
 assert (d['groups']<=d['counts']).all()and np.array_equal(d['counts'][1],d['counts'][2]+d['counts'][3])
 for h in d['shuffle']:
  np.testing.assert_array_equal(np.sort(h),np.arange(T))
  np.testing.assert_array_equal(d['counts'][0,h]>0,d['counts'][0]>0)
 for j,task in enumerate(rule.LABELS):
  data=cert['training'][task]
  assert data['examples']==(d['counts'][1 if task=='sign'else 0].sum())
  assert data['chemistry']['decrement']<1.e-9
  assert all(s['decrement']<1.e-9 for s in data['scores'].values())
  unknown=d['counts'][1 if task=='sign'else 0]==0
  for scheme in (0,1,4):
   assert np.max(np.abs(d['posterior'][j,scheme,unknown]),initial=0.)<1.e-9
 return d,sha(proof)
def forecast(d):
 # Offsets are receptor constants. The measured-sign change cannot alter
 # the within-receptor order of query molecules.
 base=d['forecast'];z=np.zeros_like(base)
 values={}
 for key in ['pooled',*rule.NAMES]:
  delta=z if key=='pooled'else rule.project(d,key)
  r,s,m=base+delta
  values[key]=dict(report=r,sign=s,factor=rule.product(r,s),mass=m)
 return values
def aggregate():
 meta=metadata();base=references()[0][BASE];orders={};controls={};pins={}
 counts=np.zeros(N,'i4');forecasts={};ids=np.full((N,CUT),-1,'i2')
 evidence=np.full((N,CUT),-1,'i4')
 ledger=[]
 for k in range(4):
  d,pins[str(k)]=check(k,meta)
  q=d['q'];counts[q]+=1;current=base[q]
  ids[q]=d['ids'];evidence[q]=d['groups'][1,d['target']]
  at=forecast(d)
  for name,f in at.items():
   layer=forecasts.setdefault(name,{})
   for key,view in f.items():
    if key not in layer:layer[key]=np.zeros((N,CUT),'d')
    layer[key][q]=view
  paths=rule.held(d,current)
  chosen=np.asarray([117,18,7,7,10,4,18,2,12])
  subset={**d,'forecast':d['forecast'][:,chosen],'target':d['target'][chosen],'ids':d['ids'][chosen]}
  replay=rule.held(subset,current[chosen])
  for key,x in paths.items():
   np.testing.assert_array_equal(replay[key],x[chosen])
   if key not in orders:orders[key]=base.copy()
   orders[key][q]=x
  for j in range(24):
   null=rule.reassignment(d,current,j)
   for name,actions in null.items():
    key=name+'_'+str(j)
    if key not in controls:controls[key]=base.copy()
    controls[key][q]=actions
  for arm in rule.NAMES:
   for j,role in enumerate(rule.LABELS):
    group=1 if role=='sign'else 0
    impact=rule.project(d,arm)[j];uncertainty=d['spread'][j,rule.NAMES.index(arm),d['target']]
    ledger.append(dict(fold=k,role=role,method=arm,nominees=len(q)*CUT,
     seen=int(np.sum(d['groups'][group,d['target']]>0)),
     multiple=int(np.sum(d['groups'][group,d['target']]>=2)),
     abs_logodds=float(np.abs(impact).mean()),sd_logodds=float(impact.std()),posterior_sd=float(uncertainty.mean()),
     outside_sd=int((np.abs(impact)>uncertainty).sum()),shifted=int((np.abs(impact)>1.e-8).sum()),
     largest=float(np.abs(impact).max())))
  log('decision construction',k,len(q),len(paths),len(controls),reserve())
 assert np.all(counts==meta['safe'])and len(orders)==40 and len(controls)==96
 assert all(np.array_equal(x[~meta['safe']],base[~meta['safe']])for x in (*orders.values(),*controls.values()))
 if SAVED.exists():
  old=read(SAVED)
  assert set(old)==set(orders)
  for key,w in orders.items():np.testing.assert_array_equal(w,old[key])
 else:compressed(SAVED,**orders)
 return meta,base,ids,evidence,forecasts,orders,controls,pins,ledger

def amounts(p,trial,baseline):
 val=metrics(p,trial);ref=metrics(p,baseline)
 mask=p['n']>0
 return dict(map10=float(val['map10'][mask].mean()),delta=float((val['map10'][mask]-ref['map10'][mask]).mean()),
    active_delta=int(val['active'].sum()-ref['active'].sum()),weak_delta=int(val['weak'].sum()-ref['weak'].sum()),
    moved=int((trial!=baseline).any(1).sum()),orders=digest(trial))
def recalibrated(a,q,ids,forecasts,evidence,minimum=0):
 candidates=ids[q];ii=np.broadcast_to(q[:,None],candidates.shape)
 signed=a['signed'][ii,candidates];included=evidence[q]>=minimum
 rows=[]
 for task in rule.METRICS:
  use=included&(signed!=0)if task=='sign'else included
  outcome=(signed!=0)if task=='report'else signed>0
  scores={k:f[task][q][use]for k,f in forecasts.items()}
  matches=[(v,'pooled')for v in rule.NAMES]+[('shared','entity'),('shared','rewired'),('entity','equal'),('entity','dense')]
  if minimum:matches=[('entity','pooled'),('shared','entity')]
  selected=compare_predictions(scores,matches,outcome[use],ii[use],candidates[use],a['groups'],task)
  # Each correction is a receptor-specific constant inside its fitted fold.
  # A pooled receptor contrast can still reflect four different offsets.
  unit=a['fold'][ii[use]].astype('i8')*TGT+candidates[use]
  macro={key:grouped_auc(score,outcome[use],unit)for key,score in scores.items()}
  for v in selected:
   v['minimum_support_groups']=minimum
   g0,u=macro[v['model']];g1,w=macro[v['reference']]
   np.testing.assert_array_equal(g0,g1)
   if task in ('report','sign','mass'):np.testing.assert_array_equal(u,w)
   v.update(mixed_fold_targets=len(g0),within_fold_protein=u.mean(),within_fold_protein_delta=float((u-w).mean()))
  rows.extend(selected)
 return rows

def evaluate_all():
 meta,base,ids,evidence,forecast,orders,controls,pins,ledger=aggregate()
 # Future identities and measurements are unavailable to construction. Only
 # now evaluate the sealed proposals against the two observed sign banks.
 for name,v in BENCH_HASH.items():assert sha(BANK/name)==v
 a=bank();p=bank(True);q=np.flatnonzero(meta['safe'])
 baseline=pooled_later(p,base)
 ref=metrics(p,baseline)['map10'][p['n']>0].mean()
 assert abs(ref-.7577923104863856)<1.e-12
 full={k:pooled_later(p,v)for k,v in orders.items()}
 independence(p,full,baseline)
 rows=[];contrasts=[];groups=[];negative=[];null=[];discrimination=[]
 valid=meta['safe']
 subsets=dict(later=valid,single_doc=valid&(meta['documents']==1),novel=valid&(a['sim']<.5),
    unfamiliar=valid&(a['sim']<.35),one=valid&(a['n']==1),multiple=valid&(a['n']>1),
    earlier=valid&(meta['minimum']<2024),d2024=valid&(meta['minimum']==2024),d2025=valid&(meta['minimum']==2025),
    **{f'fold{k}':valid&(meta['fold']==k)for k in range(4)})
 for name,proposal in full.items():
  method,role=name.split('__')
  detail=row(p,name,proposal,baseline,'pooled',None,BASE)
  rows.append(detail)
  if role.startswith('order_'):assert not any(detail[f'{side}_{how}']for side in ('active','weak')for how in ('added','lost'))
  if role.startswith('direct_')and method!='pooled':
   k='pooled__'+role;contrasts.append(row(p,name,proposal,full[k],'pooled',None,k))
  if method=='shared':
   for source in ('entity','rewired'):
    k=source+'__'+role
    if k in full:contrasts.append(row(p,name,proposal,full[k],'pooled',None,k))
  if method=='entity'and role in ('order_factor','admit_factor','admit_mass','supported_factor'):
   for group,sub in subsets.items():groups.append(row(a,name,orders[name],base,group,sub,BASE))
  if method=='entity'and role in ('order_factor','order_mass','admit_factor','admit_mass'):
   real=amounts(p,proposal,baseline)
   alternatives=[]
   for j in range(24):
    counter=amounts(p,pooled_later(p,controls[role+'_'+str(j)]),baseline)
    alternatives.append(counter['map10'])
    negative.append(dict(name=name,index=j,**counter))
   null.append(dict(name=name,replicates=len(alternatives),actual=real['map10'],null_mean=np.mean(alternatives),
      lo=np.quantile(alternatives,.025),hi=np.quantile(alternatives,.975),delta=real['map10']-np.mean(alternatives),
      null_ge=int(np.sum(np.asarray(alternatives)>=real['map10'])),
      tail=float((1+np.sum(np.asarray(alternatives)>=real['map10']))/25)))
 for n in [0,2]:discrimination.extend(recalibrated(a,q,ids,forecast,evidence,n))
 del controls,forecast;gc.collect()
 tests=sensitivity(p,full,baseline)
 tables=[table('intercept_'+label,x)for label,x in [
   ('summary',rows),('paired',contrasts),('subgroups',groups),('identity',negative),('null',null),
   ('discrimination',discrimination),('randomization',tests),('effects',ledger)]]
 done('intercept_read',[SAVED,*tables],development=True,production=False,studies=sha(ROLE),sources=pins,
    outcomes=BENCH_HASH,references=OLD,script=sha(Path(__file__)),policy=sha(HERE/'intercept_policy18.py'),
    comparator=float(ref),models=len(rows),controls=len(negative),peak=reserve(),
    scope='Original retrospectively grouped development. Chosen targets and measurements of the receiving studies are unavailable to all interventions.')
 for r in rows:
  if r['name'].startswith('entity__')or r['name'].startswith('pooled__'):
   log(r['name'],round(r['map10'],7),round(r['map10_delta'],7),int(r['active_delta']),int(r['weak_delta']))
if __name__=='__main__':evaluate_all()
