"""Portable scoring functions. Rebuild only with rank_emit18.py."""
from bench import *
from admit import Rule,best
from aigis.phase17 import competition
from aigis.phase17.calibration import select
from aigis.phase15.molecular import dose
JOBS=('active','observed','conditional','rank')
LEFT,RIGHT=np.triu_indices(10,1)
MEMORY={'balanced':Rule('selective',6,1,.30,guard='dual'),'screen':Rule('screened',5,2,.22,guard='weak'),
 'enter':Rule('triage',5,2,.31)}
def solve(s,v,loc,weight=1.):
 gaps=np.ascontiguousarray(s[:,LEFT]-s[:,RIGHT]+4.5*v*weight,'f')
 return take(loc,dose.solve(gaps))

def transform(outputs):
 a=outputs['active'];m=outputs['observed'];c=outputs['conditional']
 factor=log_expit(m)+log_expit(c);raw=log_expit(a)
 weakness=log_expit(m)+log_expit(-c)
 prior=.62*raw+.38*factor
 select=prior+.24*log_expit(c)-.20*np.logaddexp(0.,weakness+3.7)
 return dict(marginal=raw,factor=factor,priority=prior,selective=select,observed=m,conditional=c,weak=weakness,
     **({'rank':outputs['rank']}if 'rank'in outputs else{}))

def ten_gap(ids,x):
 score=np.where(ids>=0,x,-1.e4)
 return np.where(ids>=0,score-np.partition(score,-10,axis=1)[:,-10:-9],0.)

def deltas(valid_ids,current,base):
 # Compare the candidate to its own cohort of rivals under the same model.
 # A fixed degree of shrinkage guards noisy differences in sparse history.
 def gap(key):return ten_gap(valid_ids,current[key])-ten_gap(valid_ids,base[key])
 confirmed=current['conditional']-base['conditional']
 weak=current['weak']-base['weak']
 ascertain=gap('observed')
 admission=.55*gap('marginal')+.45*ascertain
 correction=gap('priority')
 ranking=gap('rank')if 'rank'in current else gap('selective')
 order=.72*correction+.28*ranking
 # Favour a measured-sign correction only when there is independent
 # evidence of a realistic chance of measuring the pair.
 confidence=.5*(expit(base['observed']+3.1)+expit(current['observed']+3.1))
 risk=confidence*(.54*confirmed-.46*weak)
 aligned=(admission*order>0.)&(order*ascertain>0.)
 agreement=np.where(aligned,np.sign(order)*np.minimum(abs(admission),abs(order)),0.)
 def gate(x):return np.where(valid_ids>=0,x.clip(-2.8,2.8),0.)
 return dict(admission=gate(admission),order=gate(order),weak=gate(risk),agreement=gate(agreement))

def predict(pkt,name):
 return {tag:pkt[name][:,:,i].astype('f')for i,tag in enumerate(JOBS)}

def evidence(head):
 raw=transform(head)
 c=raw['conditional'];r=head['rank']
 cue=.74*raw['priority']+.26*r
 safety=.78*raw['selective']+.22*r-.30*np.logaddexp(0.,raw['weak']+3.1)
 return dict(reported=raw['marginal'],weak=raw['weak'],siblings=raw['factor'],confirmed=c,triage=cue,
     selective=.55*cue+.45*safety,screened=safety,ordered=.52*cue+.48*r)

def centre(ids,x):
 v=np.where(ids>=0,x,-1.e6)
 return np.partition(v,-10,axis=1)[:,-10:-9]

def extend(original,forecast,ids,scale,bias,prior_limit):
 # Align a new candidate to rank ten of the same native score and query.
 # A new donor has no entitlement to a slot. The cost is applied before
 # the normal admission decisions and the original challenge pass.
 native=ids[:,:72]
 u=centre(native,original)
 gap=forecast[:,72:]-centre(native,forecast[:,:72])
 scores=u+scale*gap.clip(-8.,prior_limit)-bias
 return np.column_stack((original,np.where(ids[:,72:]>=0,scores,-1.e6))).astype('f')

def solve_extended(ids,effect,e,left,right,challenge):
 start,loc,s=select(ids,left,right)
 i=loc[:,LEFT].astype('i4');j=loc[:,RIGHT].astype('i4')
 valid=(i<72)&(j<72)
 lower=np.minimum(i,j)
 loc0=np.where(valid,lower*(2*72-1-lower)//2+abs(j-i)-1,0)
 dose=np.where(valid,take(effect,loc0)*np.sign(j-i),0.).astype('f')
 assert not np.any(dose[~valid])
 chosen=solve(s,dose,loc)
 first=competition_out(ids,chosen,challenge)
 final=e.independent(first).astype('i2')
 return first,final

def competition_out(ids,slots,u):
 return take(ids,competition.exchange(slots,u,protect=4,limit=3,cost=.46))

def through(z,prepared,e,entry,order):
 ids=z['ids'];m,loc,s=select(ids,entry.astype('f'),order.astype('f'))
 i,j=loc[:,LEFT].astype('i4'),loc[:,RIGHT].astype('i4')
 low=np.minimum(i,j);where=low*(2*ids.shape[1]-1-low)//2+abs(i-j)-1
 dose=np.empty((len(loc),len(LEFT)),'f')
 for q,arr in prepared:dose[q]=take(arr,where[q])*np.sign(j[q]-i[q])
 positions=solve(s,dose,loc)
 exposed=competition_out(ids,positions,z['challenge'])
 return exposed,e.independent(exposed).astype('i2')

def induced(z):
 active=log_expit(z['active']);conditional=log_expit(z['conditional']);bad=log_expit(-z['conditional'])
 factor=log_expit(z['recorded'])+conditional
 weakness=.60*log_expit(z['weak'])+.40*(log_expit(z['recorded'])+bad)
 mixed=.61*active+.39*factor
 correction=conditional.clip(-6.,0.)
 risk=np.logaddexp(0.,weakness+3.45)
 selective=mixed+.24*correction-.19*risk
 covered=mixed+.44*correction-.56*risk
 balanced=.49*z['active']+.16*z['recorded']+.35*factor+.11*correction
 return dict(reported=active,siblings=factor,weak=weakness,confirmed=z['conditional'],triage=mixed,
  selective=selective,screened=covered,balanced=balanced)

def exchange(a,ids,src,scores,base,policy):
 out=base.copy()
 for lo in range(0,N,480):
  sl=slice(lo,min(N,lo+480))
  out[sl]=policy.apply(ids[sl],src[sl],out[sl],{k:v[sl]for k,v in scores.items()})
 return out

def available(v):
 return transform({tag:score[:,:72]for tag,score in v.items()})

def route(name,head,match,ids,v,e,pre,geo):
 scores=evidence(head)
 baseline=available(match);current=available(head)
 chemistry={'agreement':geo}
 signal=deltas(v['ids'],current,baseline)
 old=chemistry['agreement']
 for tag,x in [('direct',scores['triage']),('rank',head['rank'])]:
  yield 'source_'+tag,best(ids,x)
 change=signal['agreement']
 # A second rule admits a positive correction only if the two new
 # estimates of reported activity (joint and conditional) both agree.
 def diff(tag):return ten_gap(v['ids'],current[tag])-ten_gap(v['ids'],baseline[tag])
 d1=diff('factor');d2=diff('marginal')
 agree=np.where(d1*d2>0,np.sign(d1)*np.minimum(abs(d1),abs(d2)),0.).clip(-2.8,2.8)
 # Require neutral or corroborating conditional change for boosts.
 risk=signal['weak']
 selective=np.where(agree*risk>=0.,.73*agree+.27*risk,0.)
 a=v['entry']+.31*old;b=v['priority']+v['boost']+.16*old;c=v['challenge']+.12*old
 for policy,delta,admit,order,challenge in [('consensus',change,.31,.16,.12),
      ('factor',agree,.32,.22,.12),('guarded',selective,.4,.27,.13),('ordering',change,0.,.28,0.)]:
  _,out=through({**v,'challenge':c+challenge*delta},pre,e,a+admit*delta,b+order*delta)
  yield policy,out
 # Broader proposals are appended after applying the role-specific changes.
 # New positions with no archived pair dose receive exactly zero pair effect.
 policy=scores['selective']
 entry=extend(a+.31*change,policy,ids,.94,.45,3.5)
 order=extend(b+.16*change,policy,ids,.81,.45,3.)
 rival=extend(c+.12*change,policy,ids,.71,.60,2.6)
 yield 'expanded',solve_extended(ids,pre[0][1],e,entry,order,rival)[1]

def area_influence(score,truth,group,n):
 y=np.asarray(truth,bool);s=score.astype('d')
 p=s[y];w=s[~y];u=np.sort(p);v=np.sort(w)
 def below(a,b):
  return (np.searchsorted(b,a,side='left')+np.searchsorted(b,a,side='right'))/(2.*len(b))
 pos=below(p,v);neg=1.-below(w,u)
 estimate=pos.mean()
 assert np.isclose(estimate,neg.mean(),atol=1.e-12)
 z=np.bincount(group[y],weights=(pos-estimate)/len(p),minlength=n)
 z+=np.bincount(group[~y],weights=(neg-estimate)/len(w),minlength=n)
 assert abs(z.sum())<1.e-8
 return estimate,z

def ci_delta(value,influence,count):
 assert count>1
 s=np.sqrt(count/(count-1)*np.dot(influence,influence))*student.ppf(.975,count-1)
 return float(value),float(value-s),float(value+s)

def grouped_auc(scores,truth,group):
 # A shared ordering of all score values preserves ties exactly. The integer
 # group offset then permits within-group rank lookup without dense products.
 keys,g=np.unique(group,return_inverse=True);g=g.ravel()
 _,rank=np.unique(scores,return_inverse=True);rank=rank.ravel()
 tag=g.astype('i8')*(len(rank)+1)+rank
 q=g[truth];n=np.bincount(g[~truth],minlength=len(keys));m=np.bincount(q,minlength=len(keys))
 start=n.cumsum()-n
 reference=np.sort(tag[~truth])
 lower=np.searchsorted(reference,tag[truth],side='left')-start[q]
 upper=np.searchsorted(reference,tag[truth],side='right')-start[q]
 sum_rank=np.bincount(q,weights=.5*(lower+upper),minlength=len(keys))
 ok=(m*n)>0
 return keys[ok],sum_rank[ok]/(m[ok]*n[ok])

def compare_predictions(scores,contrasts,truth,q,t,groups,scope):
 if len(q)==0 or min(truth.sum(),(~truth).sum())==0:return []
 groups0,ix=np.unique(groups[q],return_inverse=True);ix=ix.ravel()
 m=len(groups0)
 matrices={}
 for k,v in scores.items():
  auc,der=area_influence(v,truth,ix,m)
  q0,within=grouped_auc(v,truth,q)
  t0,protein=grouped_auc(v,truth,t)
  ll=np.logaddexp(0.,v*(1.-2.*truth))
  brier=(expit(v)-truth)**2
  matrices[k]=(auc,der,within,protein,ll,brier)
 out=[]
 for k,j in contrasts:
  tag=dict(scope=scope,model=k,reference=j,measured=len(q),active=truth.sum(),queries=np.unique(q).size,
   groups=m,proteins=np.unique(t).size,mixed_queries=len(q0),mixed_proteins=len(t0))
  a=matrices[k];b=matrices[j]
  if m>1:
   d,lo,hi=ci_delta(a[0]-b[0],a[1]-b[1],m)
  else:d,lo,hi=a[0]-b[0],None,None
  tag.update(auc=a[0],control=b[0],delta=d,low=lo,high=hi)
  for s,n,x in [('within_query',2,groups[q0]),('within_protein',3,t0),('logloss',4,ix),('brier',5,ix)]:
   u=a[n];v=b[n];d,lo,hi=ci(u-v,x)
   tag[s]=u.mean()if len(u)else None;tag[s+'_control']=v.mean()if len(u)else None
   tag[s+'_delta']=d;tag[s+'_low']=lo;tag[s+'_high']=hi
  out.append(tag)
 return out

def independence(a,orders,baseline):
 # Reimplement AP@10 by summing inverse rank contributions for recorded
 # active targets only. Compare to the main vectorized scorer on all rows.
 values={}
 for key,order in orders.items():
  q=np.arange(len(order))
  t=(a['signed'][q[:,None],order]==1)
  vector=np.zeros(len(order),'d')
  hits=np.zeros(len(order),'i4')
  for i in range(10):
   hits+=t[:,i]
   vector[t[:,i]]+=hits[t[:,i]]/(i+1)
  vector/=np.maximum(a['n'],1)
  np.testing.assert_allclose(vector,metrics(a,order)['map10'],atol=2.e-15,rtol=0.)
  values[key]=vector
 return values

def sensitivity(a,streams,reference):
 live=a['n']>0
 y=metrics(a,reference)['map10']
 names=list(streams);values=independence(a,streams,reference)
 keys,g=np.unique(a['groups'][live],return_inverse=True);g=g.ravel()
 # Positive-query AP sums within each chemical group. Signs are drawn by
 # whole groups. All policies share the same signs in each permutation.
 joined=np.stack([np.bincount(g,weights=(values[name]-y)[live],minlength=len(keys))for name in names],axis=1)
 denom=np.linalg.norm(joined,axis=0);denom=np.maximum(denom,1.e-12)
 score=joined.sum(0)/denom;draws=8192
 null=np.zeros(len(names),'i4');peak=null.copy()
 rng=np.random.default_rng(91505)
 for _ in range(draws//128):
  signs=rng.integers(0,2,size=(128,len(keys)),dtype='i1')*2.-1
  trial=(signs@joined)/denom
  null+=(np.abs(trial)+1.e-11>=np.abs(score)).sum(0)
  peak+=(np.abs(trial).max(1,keepdims=True)+1.e-11>=np.abs(score)).sum(0)
 result=[]
 for i,key in enumerate(names):
  d=joined[:,i];order=np.argsort(-np.abs(d));n=18164
  value=dict(policy=key,positive_queries=int(live.sum()),network_effective_groups=int((np.abs(d)>1.e-12).sum()),
     improved_groups=int((d>1.e-12).sum()),hurt_groups=int((d<-1.e-12).sum()),groups=len(keys),
     delta=d.sum()/n,largest_group=d[order[0]]/n,leave_one_min=(d.sum()-d.max())/n,
     leave_one_max=(d.sum()-d.min())/n,remove_five_largest=d[order[5:]].sum()/n,
     draws=draws,raw_randomization=(null[i]+1)/(draws+1),max_abs_randomization=(peak[i]+1)/(draws+1))
  result.append(value)
 return result

def condition(q,view,missing,offset):
 head=predict(view,q)
 if missing.any():
  for name in head:head[name][missing]=offset[name][missing]
 return head

def joined_signs(bundle,a,z,ids,signs):
 outcomes=labels(a,ids);contrasts=list(bundle['tests'])
 passed=bundle['mask'];records=[];supply=[]
 for label,isnew in [('native',False),('proposed',True)]:
  mask=((np.arange(ids.shape[1])>=72)==isnew)[None,:]&(ids>=0)&passed[:,None]
  q,j=np.where((outcomes!=0)&mask)
  models={arm:s[q,j]for arm,s in signs.items()};tests=contrasts.copy()
  if not isnew:
   models['archive']=z['conditional'][q,j]
   for arm in bundle['methods']:
    key=arm+'_blend';models[key]=.72*models['archive']+.28*models[arm]
    tests.append((key,'archive'))
   tests.extend((u+'_blend',v+'_blend')for u,v in contrasts)
  records.extend(compare_predictions(models,tests,outcomes[q,j]>0,q,ids[q,j],a['groups'],label))
  recovered=((outcomes==1)&mask).any(1)
  partial=(outcomes[:,:72]==1).sum(1)==0
  support=bundle['z']['support']
  supply.append(dict(region=label,queries=int(passed.sum()),occupied=int(mask.sum()),measured=len(q),
     active=int((outcomes[q,j]==1).sum()),weak=int((outcomes[q,j]<0).sum()),with_active=int(recovered.sum()),
     without_native_active=int((recovered&partial).sum()),with_zero_history=int((support[ids[q,j]].sum(1)==0).sum())))
 return records,supply

def difference(a,new,original,name,control,mask,scope):
 valid=mask&(a['n']>0)
 r=dict(policy=name,reference=control,scope=scope,queries=int(mask.sum()),positive=int(valid.sum()),
     groups=len(np.unique(a['groups'][mask])))
 for k in ('map10','hit1','recall10','active','weak','choice'):
  count=k in ('active','weak')
  choose=mask if count else valid
  if k=='choice':choose=valid&(a['nw']>0)
  if not choose.any():continue
  d,lo,hi=ci((new[k]-original[k])[choose],a['groups'][choose],count)
  stat=np.sum if count else np.mean
  r.update({k:stat(new[k][choose]),k+'_control':stat(original[k][choose]),k+'_delta':d,k+'_low':lo,k+'_high':hi})
 return r

def paired(bundle,a,orders,ids,blind):
 p=bank(True);review=pooled_later(p,a['rank_review'])
 mask=bundle['mask'];new=ids[:,72:]
 reference=blind['annotated__enter']
 previous0=pooled_later(p,reference)
 assert abs(metrics(p,previous0)['map10'][p['n']>0].mean()-.755688617)<1.e-8
 summary=[];frontier=[];changes=[];groups=[];coded={}
 raw={k:metrics(a,v)for k,v in orders.items()}
 full={k:metrics(p,pooled_later(p,v))for k,v in blind.items()}
 full['original']=metrics(p,p['orig'])
 def sparse_active(status):
  target=np.flatnonzero(status)
  return (a['signed'][:,target]>0).any(1)
 supp=bundle['z']['support']
 strata={'distant':a['sim']<.5,'novel':a['sim']<.35,'sparse':sparse_active(a['sparse']),'multiple':a['n']>1,
       'mixed':(a['n']>0)&(a['nw']>0),'no_prior':sparse_active(supp.sum(1)==0),'rare_prior':sparse_active(supp.sum(1)<25),
       **{f'fold{i}':a['fold']==i for i in range(4)}}
 if bundle['kind']=='spatial':
  cue=bundle['z']['physical']
  strata.update(one_conformer=cue[:,0]==1,three_conformers=cue[:,0]==3,flexible=cue[:,4]>=np.quantile(cue[mask,4],.75))
 for name,v in orders.items():
  validate(v,a['ok'])
  arm,rule=name.split('__')
  if rule.startswith('source_'):
   rec=row(a,name,v,orders['base__'+rule],mask=mask,scope='common_later',refname='base')
  else:
   x=pooled_later(p,v)
   rec=row(p,name,x,review,scope='pooled',refname='review')
   coded[name]=v
   totals=metrics(p,x)
   controls=['original','native_enter','annotated__enter']
   if rule in ('screen','balanced'):controls.extend(['native_'+rule,'annotated__'+rule])
   for control0 in controls:frontier.append(difference(p,totals,full[control0],name,control0,np.ones(ALL,bool),'pooled'))
  yy=labels(a,v)
  extra=(v[:,:,None]==new[:,None,:]).any(2)&mask[:,None]
  fresh=extra&~(v[:,:,None]==a['rank_review'][:,None,:]).any(2)
  summary.append(dict(**rec,proposal_exposure=extra.sum(),proposed_active=((yy==1)&extra).sum(),
     proposed_weak=((yy==-1)&extra).sum(),novel_active=((yy==1)&fresh).sum(),novel_weak=((yy==-1)&fresh).sum()))
  for treatment,comparison in bundle['tests']:
   if treatment!=arm:continue
   oldkey=comparison+'__'+rule
   changes.append(difference(a,raw[name],raw[oldkey],name,comparison,mask,'common_later'))
   if rule not in ('source_direct','consensus','expanded','enter','balanced','screen'):continue
   for group0,sel in strata.items():
    if not (mask&sel).any():continue
    groups.append(difference(a,raw[name],raw[oldkey],name,comparison,mask&sel,group0))
 scope=sensitivity(a,coded,reference)
 return dict(summary=summary,frontier=frontier,contrasts=changes,groups=groups,sensitivity=scope)

SOURCE_DIGESTS={'series_intervene18': 'f6cdd3e8b064697902d75624874ae36eb4c83a33dc10bbbfd439638d37e65a56', 'series_deep_apply18': '267f2f8b7d3931a1f713365cafa62711dcbe3a44e67f80299ea0c432d443d49e', 'dose18': '9d33487316efe00b062ebb84c874e72ab258d2a8e0945ab93ff0266993cb99aa', 'memory_eval18': '089d05f3b099a5c052e2f9a96aaf8207b80794c1fa0a2eb787cd5d270e7ec7f2', 'breadth_replay18': '535c49e131ea4f4cf9cb35087c07011892af0e80d4086681882d6e8fa35406b1', 'coactive_eval18': '174bf29d80e3f7754e3f7a4f4b8da4ca3e2293f7e6ef85275b5c0690c5f10131', 'direction_discrimination18': '531f5b8f849aa1faeac9108746fb6449d70759c8348526ccfea9814cf674d0fc', 'molecular_verify18': 'd89c8ad74f5f64762fadb670f5881eaeec114811da92bffe39c312698219e846', 'operator_delivery18': '97d5349f4545d6ca35c603f07907e1196e6c9a9c0946673b42306611c5e98684', 'admit': 'fa24a92111282e1fdc33648fb5deb060f648e3c8e1ca842b9508af5728f190c6', 'bench': '084ac80a3008ba0eb52bc2713a9df103781d8bf9fa5330e1dded414aac395931'}
