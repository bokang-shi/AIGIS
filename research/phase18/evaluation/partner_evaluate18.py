"""Paired, frozen assessment of donor-partner Independent Prediction routing.

The historical arm is kept separate. Corrected and extended rankings contain
development calibration. The evaluation labels below are read only for scoring.
"""
from partner_read18 import *
from score18 import _pair_rank
from partner_stack18 import anchor_orders
from partner_policy18 import Routing,KEYS
from partner_freeze18 import audit
from rank_depth_screen18 import metrics0
from rank_guard_ci18 import (signature,observations,quantities,strict_dual,
   hit_uncertainty,attribution_by_target,discrimination,contrast,compare,
   count,level,exposures,dual_active,assets)
from coactive18 import leverage
from rank_guard_direction18 import compare_one
import pandas as pd
CODE=('partner_freeze18','partner_evaluate18','rank_depth_screen18','rank_guard_ci18',
 'rank_guard_direction18','rank_weighted_eval18','rank_contrasts18','coactive18','score18')
STAGES={'base':('historical','exchange','keep'),'extended':('extended',)}
REFERENCES={'historical':'preserve_full_high_both','exchange':'corrected','keep':'corrected','extended':'depth_four'}
GATES={'keep':'broad_early','exchange':'broad_new','extended':'eligible_early'}
MATCHED={'screened':'one_hard_balanced','multiview':'bio_soft_balanced'}
def folder_for(name,stage):return OUT/name/stage
def control(name,stage):
 obj,ids,v,z,proof=source(name)
 s=verify(name,obj,z,proof)
 r=OUT/name/'routing.json'
 record=sm.load(r)
 assert record['axis']==sm.AXIS and record['guard']==sm.GATE and record['task']==name
 assert record['fit']==sm.sha(OUT/name/'ready.json')==proof['partner']
 assert record['export']==sm.sha(H/'partner_export18.py') and record['bank']==SOURCES[name]
 bank=Routing(r.with_suffix('.npz'),record['sha256'],SOURCES[name],s.direct)
 assert record['identities']=={k:sm.stamp(a)for k,a in bank.tables.items()}
 ctrl,u,c,refs=anchor_orders(s,signature(),external=(stage=='extended'))
 ctrl['preserve_full_high_both']=z['preserve'][:,:10].copy()
 if stage=='base':assert 'depth_four'not in ctrl
 desc=dict(source=proof,inputs=refs,table=sm.sha(r),arm=s.name,stage=stage,freeze=audit(),guard=sm.GATE,axis=sm.AXIS,
      code={k+'.py':sm.sha(H/(k+'.py'))for k in CODE})
 return s,bank,ctrl,ids,v,u,c,z['ids'],desc
def issue(s,bank,base,ids,v,u,c,key):
 if key=='historical':c=u=None
 rng=np.random.default_rng(1883)
 perm=np.r_[rng.integers(s.n,size=126),0,s.n-1,2,0]
 preds={'incoming':base}
 args=(base,ids,v,u,c)
 repeat=[None if x is None else x[perm]for x in args]
 for method in KEYS:
  p=bank.rank(*args,policy=key,method=method)
  sm.same(p[perm],bank.rank(*repeat,policy=key,method=method))
  surv=(p[:,:,None]==base[:,None,:]).any(2)
  if method==KEYS[0]:
   kept=surv.copy()
   original=p[kept]
  else:
   sm.same(kept,surv);sm.same(original,p[kept])
  assert not s.direct[p[~surv]].any()
  preds[method]=p
 assert np.all((~kept).sum(1)<=3)
 return preds,dict(changed=count((~kept).any(1)),positions=count(~kept),position_mask=sm.stamp(kept),
           kept=sm.stamp(original),sample=sm.stamp(perm))
def location(s,slate,orders):
 reference=orders['incoming']
 ref=_pair_rank(slate,s.q,s.t)
 initial=_pair_rank(reference,s.q,s.t)
 arr=s.direct[s.t]
 assert not (arr&(ref>0)).any()
 names=assets()[1]['acc'];rows=[]
 for k in KEYS:
  p=_pair_rank(orders[k],s.q,s.t)
  new=(p>0)&(initial==0)
  assert not arr[new].any()
  for label in (0,1):
   eligible=(s.y==label)&~arr
   gained=eligible&new
   for name,mask in [('prefix12',(ref>0)&(ref<=12)),('rank13_160',ref>12),('outside160',ref==0)]:
    ok=mask&eligible;hit=gained&mask
    targets,freq=np.unique(s.t[hit],return_counts=True)
    n=0;first=''
    if hit.any():
     j=int(freq.argmax());n=int(freq[j]);first=names[targets[j]]
    rows.append(dict(panel=s.name,method=k,active=label,depth=name,pairs=count(ok),added=count(hit),
       targets=len(targets),first=first,hits=n,remainder=count(hit)-n))
 return rows
def corroborate(s,key,lines):
 if s.name!='prot0' or key=='historical':return
 base=REFERENCES[key];policy=GATES[key]
 frame=pd.read_csv(OUT/s.name/'placement.tsv',sep='\t')
 for k,m in MATCHED.items():
  matches=frame[(frame.base==base)&(frame.model==m)&(frame.policy==policy)]
  if matches.empty:
   assert key=='extended' and k=='multiview'
   continue
  assert len(matches)==1
  expected=matches.iloc[0]
  row=next(v for v in lines if v['method']==k)
  for metric in ('map10','first','targets','dual','DA','DW','TA','TW','A','W','badD','badT'):
   assert abs(expected[metric]-row[metric])<2e-14,(k,metric,expected[metric],row[metric])
def audit_scores(s,key,ctrl,pred,slate):
 all_records={k:[]for k in ('map','hits','targets','sign','strict','dual','leverage','direction')}
 orders=pred.copy();x=observations(s)
 if key!='historical':
  orders.update({k:ctrl[k] for k in ('teacher','breadth')})
  if key=='extended':orders['corrected']=ctrl['corrected']
 tests=[('coactive',k)for k in orders if k!='coactive']
 tests.extend([('screened','incoming'),('multiview','incoming'),('screened','multiview'),
      ('report','exposure'),('similarity','exposure'),('sequence','exposure')])
 primary=[('coactive','incoming'),('multiview','incoming'),('screened','incoming'),
        ('coactive','matched'),('coactive','report'),('coactive','similarity'),('coactive','exposure')]
 main=primary[:3]
 all_records['scores']=[dict(panel=s.name,method=k,reference=REFERENCES[key],**metrics0(s,v,x))for k,v in orders.items()]
 corroborate(s,key,all_records['scores'])
 all_records['depth']=location(s,slate,pred)
 print(s.name,key,flush=True)
 print(pd.DataFrame(all_records['scores'])[['method','map10','A','W','DA','DW','TA','TW','targets','dual']].round(6).to_string(index=False),flush=True)
 scopes=[('all',s.scopes['all'],tests),('held_only',s.scopes['held_only'],primary),
      ('direct_only',s.scopes['direct_only'],main),('same_study',dual_active(s),main),
      ('cross_component_unseen',exposures.held_opposite(s)[1]['cross_component_unseen'],primary)]
 if s.name=='prot0':
  t=np.flatnonzero(assets()[1]['acc']=='P03951')
  assert len(t)==1
  ok=(level(s.n,s.q[(s.y==1)&(s.t==t[0])])==0)
  assert not ok.all()
  scopes.append(('without_P03951_active_queries',ok[s.q],tests))
 for tag,mask,trial in scopes:
  use={k:v for k,v in orders.items()if any(k in pair for pair in trial)}
  all_records['map']+=compare(s,tag,mask,use,trial)
  all_records['hits']+=hit_uncertainty(s,tag,mask,use,trial)
  if tag in ('all','cross_component_unseen','without_P03951_active_queries'):
   all_records['targets']+=attribution_by_target(s,tag,mask,use,trial)
  if tag in ('all','held_only'):
   all_records['sign']+=discrimination(s,tag,mask,use,primary)[0]
  memory()
 selected={k:quantities(s,x,v)for k,v in orders.items()if any(k in pair for pair in primary)}
 all_records['strict']+=strict_dual(s,orders,x,selected,primary)
 for k,b in primary:
  all_records['dual']+=contrast(s,x,selected[k],selected[b],k,b)
  if b=='incoming':
   all_records['leverage']+=leverage(s,x,selected[k],selected[b],k,b,assets()[1]['acc'])
   all_records['direction']+=compare_one(s,x,orders[k],orders[b],k,b)
 return all_records,orders
def run(name,stage):
 s,bank,ctrl,ids,v,u,c,slate,desc=control(name,stage)
 path=folder_for(name,stage)
 for key in STAGES[stage]:
  folder=path/key
  card=folder/'receipt.json'
  if card.is_file():
   record=sm.load(card)
   assert record['inputs']==desc and record['policy']==key
   for k,h in record['files'].items():assert sm.sha(folder/k)==h
   marker('verified',name,key,sm.sha(card));continue
  base=ctrl[REFERENCES[key]]
  preds,stats=issue(s,bank,base,ids,v,u,c,key)
  marker('issued',name,key,stats['changed'])
  files,p=audit_scores(s,key,ctrl,preds,slate)
  folder.mkdir(parents=True,exist_ok=True)
  results={}
  for k,rows in files.items():
   if not rows:continue
   f=folder/(k+'.tsv');tsv(f,rows);results[f.name]=sm.sha(f)
  sm.dump(card,dict(inputs=desc,policy=key,reference=REFERENCES[key],positions=stats,
       forecasts={k:sm.stamp(x.astype('i4'))for k,x in p.items()},files=results))
  marker('committed',name,key,sm.sha(card));del preds,p,files;gc.collect()
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('names',nargs='+',choices=tuple(SOURCES))
 parser.add_argument('--stage',default='base',choices=tuple(STAGES))
 args=parser.parse_args()
 for name in args.names:run(name,args.stage);gc.collect()
