"""Oracle headroom on approved, late development inputs only.

Eligible proteins met the same experimental and publication guards as
earlier evaluations. We never count an unmeasured label as a negative.
All candidate memberships are read from committed, same-row forecasts.
"""
from alignment_batch18 import CACHE,committed,open_inputs,meta,read,digest,residue,ROOT,HERE,PLAN,GUARD,AXIS
from rank_weighted_eval18 import setup,anchors,challenge,signature,compare,discrimination,hit_uncertainty,assets,sm,count,level
from score18 import _pair_rank,_query_metrics,_save as tsv
from partner_input18 import marker,memory
from types import SimpleNamespace
import numpy as np
import argparse,gc,pandas as pd,itertools
LOCK='dca8f8cf15d56f15af43e03ab5f25cd79a506158837e5b9760c6132231e73b16'
DIRECTIONS=('strict_all_base','strict_all_prior','strict_all_prior_sure')
COMPONENTS=('standard','projection','shared','time_conditional','shared_static','time_interaction','closed_only')
PANELS=('offaxis','supported_late')
OUT=CACHE/'ceiling'
def gate(path,journal,proof):
 j=ROOT/f'publication/journal/{journal}.json'
 keys={k.replace(chr(92),'/'):v for k,v in meta(j)['files'].items()}
 rel=path.relative_to(ROOT).as_posix();h=digest(path)
 assert h==keys[rel],journal
 proof[j.relative_to(ROOT).as_posix()]=digest(j);proof[rel]=h
 return path

def substitute(base,known,v):
 rows,columns=np.nonzero(known[base])
 use=known[base].cumsum(1)[rows,columns]-1
 out=base.copy()
 out[rows,columns]=v[rows,use]
 assert (np.diff(np.sort(out,1),axis=1)>0).all()
 sm.same(known[out],known[base])
 sm.same(out[~known[base]],base[~known[base]])
 return out

def materials(name):
 assert name in PANELS;cfg=committed(LOCK);item=cfg['inputs'][name]
 origin,direct=open_inputs(cfg,name,'direct')
 s,ix,x,ctrl,scopes,evidence,ref=challenge(name,signature())
 sm.same(ix,origin)
 weighted=anchors(s,ix,setup(x))
 assert s.direct[direct].all()and s.direct.sum()==1593
 assert s.n==len(s.back)and s.n in(2951,45119)
 assert s.direct[s.t].all()if name=='supported_late'else not s.direct[s.t].any()
 proof={};base=ROOT/'publication/results'
 def source(rel,j,*fields):
  p=gate(base/rel,j,proof);z=read(p,'origin',*fields)
  sm.same(z.pop('origin'),origin)
  return z
 prior=source(f'cross_assay/integrated_{name}.npz','assay_merge_'+name,*DIRECTIONS,'strict_restricted')
 version='integrated_rare_tree_5_all_effect'
 handoff=source(f'field_orders/{name}/{version}.npz',f'field_check_{name}_'+version,'handoff')['handoff']
 assert s.direct[handoff].all()
 timeline=source(f'timeline/slate_{name}.npz',f'time_nominate_{name}',*COMPONENTS)
 path=gate(base/f'atlas/{name}/strict_corrected.npz',f'confirmed23_strict_{name}',proof)
 raw=read(path,'unsupported','top','query','registry','omitted','extra_values','nearest')
 assert str(raw['query'])==item['panel']and str(raw['registry'])==AXIS
 assert not raw['omitted'][origin].any()
 empirical=raw['unsupported'][origin]
 sm.same(empirical[:,:10],x['empirical'])
 sm.same(raw['nearest'][origin],x['nearest'])
 if name=='offaxis':
  for k in ('shared','time_conditional'):
   a,b=open_inputs(cfg,name,k);sm.same(a,origin);sm.same(b,timeline[k])
 q=np.full(s.n,-1,'i4');q[ix]=np.arange(len(ix))
 back=q[s.q]
 for tag,eligible in scopes.items():assert np.all(back[eligible]>=0)
 if name=='offaxis':
  acc=assets()[1]['acc']
  group=np.isin(s.q,s.q[acc[s.t]=='Q08211'])
  scopes.update(no_leader=scopes['identity']&~group,hard_no_leader=scopes['hard']&~group)
  assert len(np.unique(s.q[scopes['identity']]))==2651
 else:
  target=read(ROOT/'registry/date/deploy/common.npz','target','donors')
  axis=read(ROOT/'registry/full/axis.npz','legacy_to_row')
  freq=np.zeros(len(s.direct),'i4');freq[axis['legacy_to_row'][target['donors']]]=np.bincount(target['target'])
  sm.same(freq>0,s.direct)
  scopes.update(rare=scopes['identity']&(freq[s.t]<=50),middle=scopes['identity']&(freq[s.t]>50)&(freq[s.t]<=500),
       high=scopes['identity']&(freq[s.t]>500))
 assert (np.diff(np.sort(empirical,axis=1),axis=1)>0).all()and not s.direct[empirical].any()
 for k,v in timeline.items():
  assert len(v)==len(ix)and(np.diff(np.sort(v,axis=1),axis=1)>0).all()and not s.direct[v].any()
 orders={k:substitute(prior[k],s.direct,handoff)for k in DIRECTIONS}
 orders.update(weighted_rapid=weighted['weighted_rapid'],weighted_sign=weighted['weighted_sign'],rank_priority=ctrl['rank_priority'])
 assert set(orders)==set(DIRECTIONS)|{'weighted_rapid','weighted_sign','rank_priority'}
 refs=dict(gate=GUARD,axis=AXIS,plan=LOCK,source=s.source,challenge=evidence,files=proof,
      cohort=residue(origin),measured={k:residue(m)for k,m in scopes.items()},
      handoff=residue(handoff),orders={k:residue(v)for k,v in orders.items()})
 return SimpleNamespace(s=s,name=name,ix=ix,row=back,x=x,scopes=scopes,direct=direct,empirical=empirical,
        contact_scores=raw['extra_values'][origin],top=raw['top'][origin],prior=prior,handoff=handoff,
        timeline=timeline,orders=orders,proof=refs)

def rank(d,v):
 position=np.zeros(len(d.row),'i4')
 valid=d.row>=0
 position[valid]=_pair_rank(v,d.row[valid],d.s.t[valid])
 return position

def collect(d):
 n=len(d.ix);name=d.name;s=d.s;known=s.direct;outside=name=='offaxis'
 v=d.timeline
 lists=dict(**v,empirical=d.empirical,empirical_full=d.top,direct=d.direct,
   handoff=d.handoff,restricted=d.prior['strict_restricted'],chemical=d.x['combined'],union=d.x['union'][:,int(outside)],
   support_gate=d.orders['strict_all_base'],time_gate=d.orders['strict_all_prior_sure'])
 for k in ('site','cover_standard'):
  if k in d.x:lists[k+'_short']=d.x[k]
 ranks={k:rank(d,a)for k,a in lists.items()}
 if outside:
  poolsets=dict(time=('shared','time_conditional'),contacts=('empirical','standard','projection'),
     pooled=('shared','time_conditional','empirical','standard','projection'),
     recruited=('shared','time_conditional','empirical','standard','projection','support_gate','time_gate','union'),
     historical=('standard','projection','empirical','support_gate','time_gate','union'),
     timeline_all=(*COMPONENTS,'empirical','support_gate','time_gate','union'))
  steps=(1,5,10,50,184)
 else:
  poolsets=dict(candidates=('direct','handoff','support_gate','time_gate','restricted','chemical','union'),
     old=('handoff','support_gate','time_gate','restricted','chemical','union'))
  steps=(1,5,10,24,64,112)
 for k,v in poolsets.items():
  p=np.stack([ranks[j]for j in v]);ranks[k]=np.where(p>0,p,9999).min(0);ranks[k][ranks[k]==9999]=0
 records=[];seat=[];individual=[]
 scenarios={}
 acc=assets()[1]['acc']
 for scope,eligible in d.scopes.items():
  active=eligible&(s.y==1);weak=eligible&(s.y==0)
  rep=d.row[active]
  npos=np.bincount(rep,minlength=n)
  good=npos>0
  freq=np.bincount(s.t[active],minlength=len(known));hits=freq>0
  positive=int(good.sum())
  limits={}
  for label,ranking in d.orders.items():
   r=rank(d,ranking)
   p=_query_metrics(s.n,s.q[eligible],s.y[eligible],r[eligible])
   oracle_position=(~known[ranking])if outside else known[ranking]
   limits[label]=(oracle_position,p['map10_all'][d.ix][good].mean(),count(active&(r>0)),count(weak&(r>0)))
  for k,z in ranks.items():
   for depth in steps:
    if k in lists and depth>lists[k].shape[1]:continue
    match=(z>0)&(z<=depth)
    a=active&match;w=weak&match
    qty=np.bincount(d.row[a],minlength=n)
    t=np.bincount(s.t[a],minlength=len(known))
    loc=int(t.argmax())
    count_query=int(np.count_nonzero(qty))
    ideal=np.minimum(qty[good],10)/npos[good]
    source=poolsets.get(k,(k,))
    records.append(dict(panel=name,scope=scope,pool=k,depth=depth,lists=len(source),positive=positive,
      active=int(active.sum()),weak=int(weak.sum()),possible=int(a.sum()),weak_pool=int(w.sum()),
      active_hit1=count_query/positive,any_query=count_query,all_queries=int((qty[good]==npos[good]).sum()),
      ideal_map=ideal.mean(),targets=count(t),all_targets=count(freq),target_mean=np.mean(t[hits]/freq[hits]),
      leader=acc[loc]if t[loc]else'',leader_hits=int(t[loc]),outside_leader=count(a)-int(t[loc])))
    if k not in poolsets or depth not in (10,max(steps)):continue
    for label,(positions,rate,num,weak0)in limits.items():
     take=positions&(positions.cumsum(1)<=qty[:,None])
     utility=(take*take.cumsum(1)/np.arange(1,11)).sum(1)
     fixed=float((utility[good]/npos[good]).mean())
     assert fixed<=ideal.mean()+1.e-12
     seat.append(dict(panel=name,scope=scope,pool=k,depth=depth,baseline=label,positive=positive,
       current=rate,returned=num,current_weak=weak0,available=count(a),fixed=int(take.sum()),
       free=int(np.minimum(qty,10).sum()),fixed_map=fixed,free_map=ideal.mean(),
       ordering_headroom=fixed-rate,role_headroom=ideal.mean()-fixed,nomination_headroom=1.-ideal.mean(),
       eligible_query_slots=int(positions[good].sum()),any_slot=count(positions.any(1)&good),
       role_leader=count(positions[:,0]&good)))
    if scope=='identity'and depth==max(steps):
     for q in np.flatnonzero(freq):
      row=dict(panel=name,pool=k,target=acc[q],active=int(freq[q]),hits=int(t[q]),weak=count(weak&(s.t==q)),
          weak_pool=count(w&(s.t==q)))
      for src in source:
       row[src]=count((s.t==q)&active&(ranks[src]>0))
      individual.append(row)
  base='recruited'if outside else'candidates'
  for src in poolsets[base]:
   rest=np.logical_or.reduce([ranks[v]>0 for v in poolsets[base]if v!=src])
   only=(ranks[src]>0)&~rest
   scenarios[(scope,src)]=dict(panel=name,scope=scope,pool=base,source=src,
        active=count(active&only),weak=count(weak&only),proteins=len(np.unique(s.t[active&only])))
 return dict(coverage=records,seats=seat,individual=individual,unique=list(scenarios.values()))

def summarize(name):
 d=materials(name);marker(name,'common eligibility',len(d.ix))
 outputs=collect(d)
 folder=OUT/name;folder.mkdir(exist_ok=True,parents=True)
 m=folder/'ceiling.json';code=sm.sha(HERE/'alignment_ceiling18.py')
 if m.exists():
  reg=meta(m);assert reg['proof']==d.proof and reg['code']==code
  for k,h in reg['files'].items():assert digest(folder/k)==h
 else:
  files={}
  for kind,values in outputs.items():
   t=folder/(kind+'.tsv')
   block=pd.DataFrame(values)
   block.to_csv(t,sep='\t',index=False,lineterminator='\n')
   files[t.name]=digest(t)
  sm.dump(m,dict(proof=d.proof,code=code,files=files))
 overview=pd.DataFrame(outputs['seats'])
 subset=overview[(overview.scope=='identity')&(overview.depth>10)&(overview.baseline=='strict_all_base')]
 print(subset[['pool','returned','available','fixed','free','current','fixed_map','free_map']].round(4).to_string(index=False),flush=True)
 marker(name,'ceiling',digest(m))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('names',nargs='+',choices=PANELS)
 for name in parser.parse_args().names:summarize(name);gc.collect()
