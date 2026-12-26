"""Audit frozen same-bank calibration predictions on development-only data.

Requires 50 original per-fold files with parent journals. Each paired estimate
uses the same queries, same judged labels, unaltered direct slots and original
ranks. No estimator library or campaign model is imported.
"""
from crossed_inputs18 import *
from scipy.stats import binomtest
from staged_omission18 import credit
CODE='402cc2c3315cf709b1f8601f6b0c8abfe801e876ea5dfb627b5efca963edc9a8'
ORDINARY='chemistry'
FIXED='pilot_two_banks'
def probabilities(f,c):
 obs,sign,found=np.moveaxis(f.astype('f8'),-1,0)
 assert np.isfinite(f).all() and np.all(f>=0)and np.all(f<=1)
 w=c['conditional'];p=w*obs*sign+(1-w)*found
 h=w*obs*(1-sign)+(1-w)*np.maximum(obs-found,0)
 return p,h
def recalc(ids,src,support,prob,config):
 p,h=probabilities(prob,config)
 # A row-wise offset, including direct confidence, has no effect on the order.
 raw=config['unknown_scale']*(np.log(p+.00004)+4)-4-config['weak_t']*h/(p+h+.003)-config['decay_t']*np.log(np.arange(1.,13.))
 pick=np.argsort(-raw,axis=1,kind='stable')
 recipient=~support[src]
 a,b=np.nonzero(recipient)
 ref=src.copy();ref[a,b]=ids[a,pick[a,recipient.cumsum(1)[a,b]-1]]
 return ref
def verify_slots(order,src,ids,direct):
 k=sc._top(order,len(src),AXIS);assert k.shape==src.shape
 taken=direct[src]
 same(direct[k],taken);same(k[taken],src[taken])
 assert ((k[:,:,None]==ids[:,None,:]).any(2)|taken).all()

def retrieve(name,z,meta,mode,root,config):
 n=len(z['fold']);src=z['original'];receipts=[];shifts=[]
 orders={k:np.empty_like(src)for k in (*RULES,'synchronous')}
 valid=np.zeros(n,bool)
 for cf in range(5):
  folder=root/f'results/colder/{name}/{mode}'
  path=folder/f'pred{cf}.npz';jp=root/f'journal/colder_{name}_{mode}_{cf}.json'
  record=jsonread(jp)
  files={k.replace('\\','/'):v for k,v in record['files'].items()}
  rel='publication/'+path.relative_to(root).as_posix()
  assert record['source']==meta['sha256'] and files[rel]==sha(path)
  assert hashlib.sha256(json.dumps(record['folds'],sort_keys=True).encode()).hexdigest()==record['cross']
  folds=1 if mode=='chemistry'else 4
  assert len(record['folds'])==folds and len(files)==1+4*folds
  d=load(path,'index','valid','scores','synchronous',*RULES)
  ix=np.flatnonzero(z['fold']==cf);same(d['index'],ix)
  assert d['scores'].shape==(len(ix),12,3)
  assert d['valid'].dtype==bool and d['valid'].shape==(len(ix),)
  sync=np.zeros(len(ix),'i4')
  p,h=probabilities(d['scores'],config['joint_evidence'])
  for tf in range(folds):
   guard,slice_info,test,slots,whole=inspect_mask(z,meta,mode,cf,tf)
   job_guard=record['folds'][tf]
   assert guard=={k:v for k,v in job_guard.items()if k!='code'}
   assert job_guard['code']==CODE
   sync+=whole
   stem=f'publication/models/colder/{name}/{mode}/{cf}/{tf}/'
   for f in ['basis.json','conditional.txt','reported.txt','recovered.txt']:
    assert len(files[stem+f])==64
   y=z['train_label'][test][slots];pred=p[slots];risk=h[slots]
   a=y==1;w=y==0;judged=y>=0
   slice_info.update(pred_A=float(np.mean(pred)),pred_W=float(np.mean(risk)),
    pred_fraction_A=float(pred.sum()/(pred+risk).sum()),
    pred_to_observed=safe(pred.sum(),count(a)),
    A_rank_auc=sc._roc(a[judged],pred[judged])if judged.any()else np.nan,
    sign_auc=sc._roc(a[judged],(pred/(pred+risk+1e-12))[judged])if judged.any()else np.nan)
   shifts.append(slice_info)
  same(d['valid'],sync);valid[ix]=d['valid']
  for k in orders:
   verify_slots(d[k],src[ix],z['ids'][ix],z['supported']);orders[k][ix]=d[k]
   if k in RULES:same(d[k],recalc(z['ids'][ix],src[ix],z['supported'],d['scores'],config[k]))
  same(d['synchronous'][~d['valid']],src[ix][~d['valid']])
  if mode=='chemistry':same(d['synchronous'][d['valid']],d['joint_evidence'][d['valid']])
  else:
   # On slots belonging to the common target block the synchronous scoring and
   # per-candidate scoring use the same estimator. Their internal order must agree.
   group=z[mode.split('_')[0]]
   select=np.full(n,-1,'i4');select[z['q']]=group[z['t']]
   is_ok=d['valid']
   elig=(group[z['ids'][ix]]==select[ix,None])&is_ok[:,None]
   c=config['joint_evidence'];u=c['unknown_scale']*np.log(p+.00004)-c['weak_t']*h/(p+h+.003)-c['decay_t']*np.log(np.arange(1.,13.))
   expected=np.take_along_axis(z['ids'][ix],np.argsort(-np.where(elig,u,-np.inf),axis=1,kind='stable'),axis=1)
   got=d['synchronous'];mask=is_ok[:,None]&(~z['supported'][got])&(group[got]==select[ix,None])
   a,b=np.nonzero(mask);same(got[a,b],expected[a,mask.cumsum(1)[a,b]-1])
  receipts.append(dict(panel=name,mode=mode,query_fold=cf,job=record['job'],slot=record['slot'],release=record['release'],
    journal=sha(jp),output=sha(path),cross=record['cross'],slots=count(~z['supported'][src[ix]]),valid=count(d['valid'])))
 return orders,valid,shifts,receipts

def descriptive(r,q,t,y,n):
 v=sc._query_metrics(n,q,y,r)
 z=v['active']>0
 area=credit(n,q,t,y,r)
 assert np.isclose(area.sum(),v['map10_all'][z].mean(),atol=1e-11)
 return dict(v=v,z=z,area=area,hits=level(AXIS,t[(r>0)&(y==1)]),weak=level(AXIS,t[(r>0)&(y==0)]),
  MAP=float(v['map10_all'][z].mean()),MAP_cap=float(v['map10'][z].mean()),
  hit1=float(v['hit1'][z].mean()),recall=float(v['recall10'][z].mean()))
def compare(s,label,method,ref,pick,rank,before,boot,detail):
 q,t,y=s.q[pick],s.t[pick],s.y[pick];n=s.n
 assert not s.direct[t].any() or label in ('mixed','coactive')
 r=rank[pick];b=before[pick]
 a=descriptive(r,q,t,y,n);old=descriptive(b,q,t,y,n)
 pos=a['z'];pa=level(AXIS,t[y==1]);pw=level(AXIS,t[y==0]);p=pa>0
 change=a['v']['map10_all'][pos]-old['v']['map10_all'][pos]
 def ci(num,comp):
  return sc._cluster_boot(num[:,None],comp,boot,7263)[:,0]
 lo,hi=ci(change,s.component[pos])
 diff=a['hits']-old['hits'];rate=diff[p]/pa[p]
 macro_lo,macro_hi=ci(rate,np.arange(len(rate)))
 up=count(diff[p]>0);down=count(diff[p]<0)
 ap=a['area']-old['area']
 assert np.isclose(change.mean(),ap.sum(),atol=1e-12)
 base=dict(panel=s.name,scope=label,method=method,comparator=ref)
 row=dict(**base,queries=len(np.unique(q)),positive_queries=count(pos),components=len(np.unique(s.component[pos])),
      A=count(y==1),W=count(y==0),base_A=int(old['hits'].sum()),A10=int(a['hits'].sum()),dA=int(diff.sum()),
      base_W=int(old['weak'].sum()),W10=int(a['weak'].sum()),dW=int(a['weak'].sum()-old['weak'].sum()),
      MAP_base=old['MAP'],MAP=a['MAP'],delta=change.mean(),lo=lo,hi=hi,delta_cap=a['MAP_cap']-old['MAP_cap'],
      hit1=a['hit1'],hit1_change=a['hit1']-old['hit1'],recall=a['recall'],recall_change=a['recall']-old['recall'],
      active_targets=count(p),targets_hit=count(a['hits']),base_targets_hit=count(old['hits']),improved=up,regressed=down,
      tied=count(p)-up-down,macro_base=np.mean(old['hits'][p]/pa[p]),macro=np.mean(a['hits'][p]/pa[p]),
      macro_change=rate.mean(),macro_lo=macro_lo,macro_hi=macro_hi,
      p_sign=binomtest(up,up+down,.5).pvalue if up+down else 1.,
      target_AP_improved=count(ap>1e-12),target_AP_regressed=count(ap< -1e-12))
 if not detail:return row,[],[]
 omitted=omission(s.name,label,method,ref,q,t,y,r,b,s.component,boot)
 acc=assets()[1]['acc']
 for u in omitted:u['accession']=str(acc[u['omitted']])if u['omitted']>=0 else ''
 lead=next((x for x in omitted if x['screen']=='max_ap_gain'),omitted[0])
 row.update(max_ap_target=lead['accession'],without_target=lead['delta'],without_lo=lead['lo'],
  without_hi=lead['hi'],without_A=lead['dA'],without_W=lead['dW'])
 targets=[dict(**base,acc=str(acc[j]),A=int(pa[j]),W=int(pw[j]),base_A=int(old['hits'][j]),
   A10=int(a['hits'][j]),dA=int(diff[j]),base_W=int(old['weak'][j]),W10=int(a['weak'][j]),
   dW=int(a['weak'][j]-old['weak'][j]),base_credit=old['area'][j],credit=a['area'][j],delta_credit=ap[j])
   for j in np.flatnonzero(pa+pw)]
 return row,targets,omitted

def run(name,root,boot,scenario,features=True):
 s,z,info=panel(name,features)
 pre=jsonread(CROSS/'preflight.json')
 assert pre['code']==sha(H/'crossed_inputs18.py')
 assert pre['attestation'][name]['sha256']==info['sha256']
 assert pre['guard']==GATE_SHA
 pilot,_,spec=registered(s,'switchpilot')
 config=jsonread(PUB/f'journal/switchpilot_{name}.json')['spec']['config']
 candidates={PRE:z['original'],FIXED:pilot['protect_joint_evidence']}
 eligibility={};clusters=[]
 exposures=[];receipts=[]
 for mode in scenario:
  predictions,valid,items,meta=retrieve(name,z,info,mode,root,config)
  exposures+=items;receipts+=meta
  candidates[mode]=predictions['joint_evidence']
  if mode!='chemistry':
   candidates[mode+'_same']=predictions['synchronous'];eligibility[mode+'_same']=valid
  for k in RULES[1:]:
   candidates[mode+'_'+k]=predictions[k]
  stamp(name,mode,'froze',len(items),'masks')
 assert 'chemistry'in candidates
 rem={k:sc._pair_rank(v,s.q,s.t)for k,v in candidates.items()}
 known=s.direct[s.t]
 for k,r in rem.items():same(r[known],rem[PRE][known])
 masks_all=masks(s)
 held=s.scopes['held_only'];mixed=s.scopes['all']
 labels=dict(held=held,mixed=mixed,coactive=dual_active(s),both_banks=masks_all['both_banks_unseen'])
 assert np.array_equal(mixed,held|known)
 prefix=np.zeros(len(s.q),bool)
 prefix[held]=(z['ids'][z['q']]==z['t'][:,None]).any(1)
 # Classify labels using only chemistry-fold trainability in the shared reference.
 visible=np.zeros(len(s.q),bool);reported=np.zeros_like(visible);positive_prefix=np.zeros_like(visible)
 for cf in range(5):
  outside=(s.fold[s.q]!=cf)&held
  inside=held&~outside
  seen=level(AXIS,s.t[outside&prefix])>0
  registered_before=level(AXIS,s.t[outside])>0
  positive_prefix[inside]=np.isin(s.t[inside],s.t[outside&prefix&(s.y==1)])
  visible[inside]=seen[s.t[inside]];reported[inside]=registered_before[s.t[inside]]
 labels['no_other_chemistry_paper']=held&~reported
 labels['no_prefix_positive']=held&~positive_prefix
 # Concentration sensitivity defined by opportunity counts before inspecting gains.
 profile=level(AXIS,s.t[held&prefix&(s.y==1)])
 leads=np.argsort(-profile,kind='stable')[:5]
 assert (profile[leads]>0).all()
 for k in (2,5):labels['without_'+str(k)+'_most_nominable']=held&~np.isin(s.t,leads[:k])
 labels['no_prefix_target_fit']=held&~visible
 labels['other_prefix_fit']=held&visible
 labels['nomination_present']=prefix
 reports=[];targets=[];omissions=[]
 def pair(method,ref,key,pick,detail=False):
  if method in eligibility:pick=pick&eligibility[method][s.q]
  if ref in eligibility:pick=pick&eligibility[ref][s.q]
  if not np.any(pick&(s.y==1)):return
  row,profile,leave=compare(s,key,method,ref,pick,rem[method],rem[ref],boot,detail)
  reports.append(row);targets.extend(profile);omissions.extend(leave)
  if key=='held'and ref==PRE:
   stamp(name,method,'MAP %.6f delta %.6f A %+d W %+d'%(row['MAP'],row['delta'],row['dA'],row['dW']))
 for mode in scenario:
  for key,mask in labels.items():
   pair(mode,PRE,key,mask,key=='held')
   if mode!=ORDINARY and key in ('held','mixed','both_banks','other_prefix_fit'):
    pair(mode,ORDINARY,key,mask,key=='held')
  pair(mode,FIXED,'held',held,True)
  if mode!='chemistry':
   for ref in (PRE,ORDINARY,mode):
    pair(mode+'_same',ref,'synchronous',held,ref!=mode)
   if mode.startswith('family_'):pair(mode,'family','held',held)
   if mode=='family'and 'sequence'in scenario:pair(mode,'sequence','held',held)
  for rule in RULES[1:]:
   pair(mode+'_'+rule,mode,'held',held)
   pair(mode+'_'+rule,PRE,'held',held)
  for cf in range(5):
   select=held&(s.fold[s.q]==cf)
   pair(mode,PRE,f'chemistry_fold_{cf}',select)
   if mode!=ORDINARY: pair(mode,ORDINARY,f'chemistry_fold_{cf}',select)
  if mode!=ORDINARY:
   grouping=z[mode.split('_')[0]]
   for tf in range(4):
    select=held&(grouping[s.t]==tf)
    pair(mode,PRE,f'protein_fold_{tf}',select)
    pair(mode,ORDINARY,f'protein_fold_{tf}',select)
 files={'contrasts':reports,'targets':targets,'omission':omissions,'shifts':exposures,'receipts':receipts}
 return files,dict(name=name,source=s.source,inputs=info['sha256'],pilot=spec['prediction'],preflight=sha(CROSS/'preflight.json'))

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--remote',type=Path,default=BASE/'remote/publication')
 ap.add_argument('--panels',nargs='+',choices=HELD,default=list(HELD))
 ap.add_argument('--modes',nargs='+',choices=SCENARIOS,default=list(SCENARIOS))
 ap.add_argument('--bootstrap',type=int,default=2400)
 ap.add_argument('--quick',action='store_true',help='Skip repeat source feature audit after successful preflight')
 args=ap.parse_args()
 if 'chemistry' not in args.modes:raise ValueError('chemistry ablation required')
 if any(k.startswith('family_')for k in args.modes) and 'family'not in args.modes:raise ValueError('family role required')
 assert args.bootstrap>=1
 final=tuple(args.panels)==HELD and tuple(args.modes)==SCENARIOS and args.bootstrap==2400
 out=CROSS/('full' if final else 'preview');out.mkdir(exist_ok=True,parents=True)
 payload={};inputs=[]
 for name in args.panels:
  files,receipt=run(name,args.remote,args.bootstrap,args.modes,not args.quick)
  for k,v in files.items():payload.setdefault(k,[]).extend(v)
  inputs.append(receipt);gc.collect()
 for k,v in payload.items():sc._save(out/(k+'.tsv'),v)
 checks={k:sha(out/(k+'.tsv'))for k in payload}
 if final:
  assert len(payload['receipts'])==50 and len(payload['shifts'])==170
  public=[row for row in payload['contrasts']if row['scope']in ('held','synchronous','mixed','coactive','both_banks','no_prefix_positive','without_2_most_nominable','without_5_most_nominable')
     and row['method']in SCENARIOS+tuple(x+'_same' for x in SCENARIOS)]
  sc._save(H/'crossed_contrasts.tsv',public)
  sc._save(H/'crossed_fold_shift.tsv',payload['shifts'])
  checks['crossed_contrasts']=sha(H/'crossed_contrasts.tsv')
  checks['crossed_fold_shift']=sha(H/'crossed_fold_shift.tsv')
 logjson(out/'checks.json',dict(guard=GATE_SHA,axis=FULL,estimators=CODE,code=sha(Path(__file__)),
  source=inputs,outputs=checks,rows={k:len(v)for k,v in payload.items()},bootstrap=args.bootstrap,
  full=final,features_rechecked=not args.quick))
 stamp('Complete',out)
if __name__=='__main__':main()
