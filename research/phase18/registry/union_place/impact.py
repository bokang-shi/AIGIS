"""Paired descriptive analyses on signed development surfaces; no fitting."""
from verify_delivery import *
PORTABLE='05a0a19941d33e307e9895edc334c0250a8264a0e648e0f5ad278f5628694b0c'
SELECT='semantic_'+code(MAIN)
BASELINES=('semantic_early_strict','semantic_sure_full','semantic_sure_pair',*ORDER)
PRICES=tuple('semantic_'+code(k)for k in POINTS)
def light():
 item=c.item(c.pinned(OUT/'portable.json',PORTABLE));c.insist(item['qualification']==pin_api())
 u=build()
 d=c.read(c.pinned(OUT/'portable.npz',item['data']),*item['fields'])
 for k in ('arm','origin'):c.same(d.pop(k),u.x[k])
 return NS(x=u.x,roster=u.roster,diagnostics=u.diagnostics,rows=d,px=u.px,rarity=u.rarity)
def plan(rows):return dict(forecast=PORTABLE,code=c.sha(Path(__file__)),checks=rows)
def summarize(v):
 a=np.asarray(v)
 return dict(mean=float(a.mean()),minimum=float(a.min()),maximum=float(a.max()),
        q025=float(np.quantile(a,.025)),q975=float(np.quantile(a,.975)),median=float(np.median(a)))
def bootstrap(labels,seed,rep=3000):
 _,g=np.unique(labels,return_inverse=True);g=g.ravel()
 n=g.max()+1;w=np.empty((rep,n),'f')
 rng=np.random.default_rng(seed);p=np.full(n,1./n)
 for i in range(0,rep,64):
  sel=slice(i,i+64);w[sel]=rng.multinomial(n,p,size=len(w[sel]))
 return NS(weights=w,n=n,g=g)
def scores(y,mask):
 if not mask.any():return {'n':0}
 return dict(n=int(mask.sum()),map10=float(y.ap[mask].mean()),hit1=float(y.hit1[mask].mean()),
   recall=float(y.rec[mask].mean()))
def details(a,y,role):
 k=a.t;d=a.d
 # Drop any molecule connected to a study rather than retaining a co-reported query.
 q,doc=d.doc.T
 _,groups=np.unique(doc,return_inverse=True)
 ix=np.bincount(groups.ravel()).argmax()
 leader=groups.ravel()==ix
 remove=np.ones(d.n,bool);remove[q[leader]]=False
 supported=role[k.t];counts=np.bincount(k.t[k.pos],minlength=20429)
 p=int(counts.argmax());c.insist(counts[p]>0)
 tmask=k.query.copy();tmask[k.q[k.t==p]]=False
 s=NS(remove=remove,leader=leader,top=p,tmask=tmask)
 report=dict(study=int(doc[leader][0]),people=int(leader.sum()),distinct=int(len(np.unique(doc))),
     remaining=scores(y,k.query&remove),target=str(a.acc[p]),target_rows=int(counts[p]),without=scores(y,tmask))
 return report,s
def extremes(a,b,y,referent):
 # Greatest favorable single study by total AP increase, and removal of all its queries.
 q,doc=a.d.doc.T;names,idx=np.unique(doc,return_inverse=True);idx=idx.ravel()
 credit=np.bincount(idx,weights=(y.ap-b.ap)[q])
 j=int(credit.argmax());drop=np.ones(a.d.n,bool);drop[q[idx==j]]=False
 mask=a.t.query&drop
 return dict(study=int(names[j]),n=int((~drop).sum()),point=float(credit[j]/a.t.query.sum()),
       mean=float((y.ap-b.ap)[mask].mean())if mask.any()else None,
       no_largest=float((y.ap-b.ap)[a.t.query&referent.remove].mean()),
       no_common_target=float((y.ap-b.ap)[referent.tmask].mean()))
def by_target(a,y,z):
 t=a.t;N=20429;keys=np.unique(t.t)
 total=np.bincount(t.t[t.pos],minlength=N)
 w_total=np.bincount(t.t[t.weak],minlength=N)
 observed=[np.bincount(t.t[v.weak],minlength=N)for v in (y,z)]
 main,ref=observed
 return {str(a.acc[h]):dict(positive=int(total[h]),weak=int(w_total[h]),
    active=int(y.target[h]),observed_weak=int(main[h]),change=int(y.target[h]-z.target[h]),weak_change=int(main[h]-ref[h]),
    contribution=float(y.per[h]/t.query.sum()),delta=float((y.per[h]-z.per[h])/t.query.sum()))for h in keys}
def subgroup(a,r,y,z,draws,mask):
 if not mask.any():return dict(n=0)
 effect=r.interval((y.ap-z.ap)*mask,mask,draws)
 return dict(challenger=scores(y,mask),base=scores(z,mask),ap_delta=effect)
def pair_metrics(t,y,use):
 mask=t.pos&use;w=t.weak&use
 return dict(actives=int(mask.sum()),measured_weak=int(w.sum()),positive=int((mask&y.active).sum()),weak=int((w&y.weak).sum()),
    receptors=int(np.unique(t.t[mask]).size),recovered=int(np.unique(t.t[use&y.active]).size))
def event_mask(a,u,counts):
 x=u.x
 n=a.t.t;m=x['known'][n]
 groups=dict(all=np.ones(len(n),bool))
 if a.name=='offaxis':
  groups['fresh']=a.d.keep['fresh'];groups['novel']=a.d.keep['novel']
  groups['historical_rare']=u.rarity[n]>0;groups['historical_frequent']=u.rarity[n]==0
 else:
  groups['sparse']=m&(counts[n]<=10);groups['ineligible']=m&~x['compatible'][n]
  groups['eligible']=m&x['compatible'][n];groups['deep']=counts[n]>100
 groups['later']=u.roster['strict'][a.ix][a.t.q]
 return groups
def nominated(a,u):
 x=u.x;q=a.t.q;t=a.t.t
 fields={'chemical':'refine','strict':'strict','service':'supplement','queue':'unfamiliar'}
 pool={k:((x[v]if v in x else u.rows[v])[a.ix][q]==t[:,None]).any(1)for k,v in fields.items()}
 pool['direct']=pool['chemical']|pool['strict']|pool['service']
 pool['any']=pool['direct']|pool['queue']
 pool['strict_only']=pool['strict']&~pool['chemical']&~pool['service']
 pool['service_only']=pool['service']&~pool['chemical']&~pool['strict']
 pool['outside_chemical']=pool['direct']&~pool['chemical']
 pool['overlap']=pool['chemical']&pool['strict']&pool['service']
 pool['lost']=~pool['any']
 return pool
def oracle(a,mask):
 t=a.t;true=mask&t.pos
 observed=np.bincount(t.q[true],minlength=a.d.n)
 recovered=np.minimum(10,observed)
 return dict(potential=float((recovered/t.n.clip(min=1))[t.query].mean()),potential_hit1=float((recovered[t.query]>0).mean()),
    active=int(recovered.sum()),reachable=int(true.sum()),weak=int((mask&t.weak).sum()),scope=int(np.unique(t.t[true]).size))
def structure(a,u):
 x=u.x;s=a.ix;available=x['compatible'];known=x['known']
 direct=x['refine'][s];strict=x['strict'][s];history=x['supplement'][s];masked=history<0
 a1=(direct[:,:,None]==strict[:,None,:]).any(2)
 a2=(direct[:,:,None]==history[:,None,:]).any(2)
 a3=(strict[:,:,None]==history[:,None,:]).any(2)
 opp=available[direct]
 c.insist(known[direct].all()and known[strict].all()and not known[x['queue'][s]].any())
 hidden=known&~available;inter=u.rows['direct'][s]
 nslots=~available[direct]
 c.same(inter[nslots],direct[nslots])
 return dict(direct_strict=int(a1.sum()),direct_temporal=int(a2.sum()),strict_temporal=int(a3.sum()),
   all_three=int((a1&a2).sum()),missing_slots=int(masked.sum()),masked_rows=int(masked.any(1).sum()),
   masked_leader=int(masked[:,0].sum()),eligible_direct=int(opp.sum()),absent_lead=int(nslots[:,0].sum()),
   ineligible_direct=int(nslots.sum()),ineligible_seen=int(np.unique(direct[nslots]).size),max_ineligible=int(hidden.sum()),
   union=summarize(u.diagnostics['union'][s]),service=summarize(u.diagnostics['n_service'][s]),
   queue_distinct=int(np.unique(x['queue'][s]).size),raw_distinct=int(np.unique(direct).size),
   direct_distinct=int(np.unique(inter).size),missing_intersection=int((~known[inter]).sum()))
def marks(u,a):
 x=u.x;s=a.ix;eligible=u.diagnostics['lead_coverage'][s]
 rank=u.diagnostics['lead_history'][s]
 risk=~x['known'][u.rows[SELECT][s]]
 agree=(x['base'][s,0]==x['prior'][s,0])&~x['known'][x['base'][s,0]]
 ch=x['confidence'][s];direct=.68*ch+.32*x['specific_confidence'][s]
 groups=dict(**a.masks,confirmed=a.t.query&(rank==1),half=a.t.query&np.isin(rank,[2,3]),
    distant=a.t.query&(rank>3),absent=a.t.query&eligible&(rank==0),
    unfamiliar_lead=a.t.query&risk[:,0],direct_lead=a.t.query&~risk[:,0],
    chemistry_low=a.t.query&(direct<.48),chemistry_high=a.t.query&(direct>2.),
    agreement=a.t.query&agree,conflict=a.t.query&~agree,direct_only=a.t.query&(~risk).all(1),
    medium=a.t.query&risk.any(1)&~risk.all(1))
 return groups

ELIGIBILITY='b02da121bb4d04d19835bdc515ecb563ce0612a4f0e73bd40e51a4ba00290753'
def strict_masks(u):
 keys=('primary','no_extra_alias','all_reference_papers','paper_and_key','component_disjoint','transitive_all_keys')
 x=c.read(c.pinned(REAL/'rarity/eligibility.npz',ELIGIBILITY),'origin','arm',*keys)
 c.same(u.x['arm'],x.pop('arm'));c.same(u.x['origin'],x.pop('origin'))
 c.same(u.roster['strict'],x.pop('primary'))
 return x
def decomposition(a,r,u,x):
 id=a.ix;d=u.rows[SELECT][id];change=u.x['known'][d]
 if a.name=='offaxis':change=~change
 reference=u.rows['semantic_direct'if a.name=='supported_late'else 'semantic_unfamiliar'][id]
 sorted_ids=live.take(d,np.argsort(~change,axis=1,kind='stable'))
 comp=r.evaluate(a.t,sorted_ids,d);pure=r.evaluate(a.t,reference,d)
 c.same(comp.weak,x.weak);c.same(comp.active,x.active)
 adjustment=comp.ap-x.ap;allocation=pure.ap-comp.ap
 c.insist(adjustment.min()>-1.e-10)
 if a.name=='supported_late':c.insist(allocation.min()>-1.e-10)
 return dict(all_ten=pure.r,compact=comp.r,displaced=float(adjustment[a.t.query].mean()),omitted=float(allocation[a.t.query].mean()),
     lost_active=int((pure.active&~x.active).sum()),lost_weak=int((pure.weak&~x.weak).sum()))
def result(name,u,r,support):
 a=signed(r,u,name);t=a.t;s=a.ix
 base=u.rows[SELECT][s]
 report={};labels=marks(u,a)
 for k,v in strict_masks(u).items():labels[k]=t.query&v[s]
 labels['no_prior_paper_or_alias']=labels['paper_and_key']
 m=event_mask(a,u,support);group=nominated(a,u)
 once=r.evaluate(t,base,base)
 common,removed=details(a,once,u.x['known'])
 current=decomposition(a,r,u,once)
 estimates={}
 interval=bootstrap(a.d.group,1825);linked=bootstrap(a.d.target_blocks,90189)
 order=list(dict.fromkeys([*PRICES,*BASELINES,code(MAIN),'semantic_direct','semantic_unfamiliar']))
 for ref in order:
  rank=u.rows[ref][s]
  z=r.evaluate(t,rank,base)
  confidence=r.compare(t,once,z,(interval,linked))
  effect=extremes(a,z,once,removed)
  overlap=np.sum((rank[:,:,None]==base[:,None,:]).any(2),axis=1)
  known=u.x['known'][rank]
  unknown=~u.x['compatible'][rank]&known
  profile={k:scores(z,q)for k,q in labels.items()}
  pivotal={k:pair_metrics(t,z,v)for k,v in {**m,**{'origin_'+n:g for n,g in group.items()}}.items()}
  info=dict(metrics=z.r,contrast=confidence,omissions=effect,profiles=profile,events=pivotal,shared=summarize(overlap),
     unsupported=int((~known).sum()),missing=int(unknown.sum()),start_supported=int(known[:,0].sum()),
     all_supported=int(known.all(1).sum()),mixture=int((known.any(1)&~known.all(1)).sum()))
  if ref in BASELINES[:3]or ref==code(MAIN):
   info['contrasts']={k:subgroup(a,r,once,z,interval,v)for k,v in labels.items()}
   info['target']=by_target(a,once,z)
  report[ref]=info
  if ref in (SELECT,*BASELINES):c.stamp(name,ref,round(z.r['map10'],7),z.r['active'],z.r['weak'],confidence['map'],effect)
 for k,g in m.items():
  b=r.truthrow(a.d,g)
  if not b.query.any():continue
  estimates[k]={'n':b.summary}
  for z in (SELECT,*BASELINES[:3],code(MAIN)):
   estimates[k][z]=r.evaluate(b,u.rows[z][s],base).r
 ceilings={k:oracle(a,p)for k,p in group.items()}
 c.stamp('receptor and study',name,common,'envelope',ceilings['any'],'memory',r.status())
 return dict(identity=r.signature(a.d),population=t.summary,counts=structure(a,u),largest=common,support=estimates,
    component=ELIGIBILITY,ceiling=ceilings,decomposition=current,anchor=SELECT,results=report)
def main():
 u=light();known=c.tables();counts=qcap.strength(known)
 c.same(known.known,u.x['known']);r=qcap.imports()
 out={}
 for name in PANELS:out[name]=result(name,u,r,counts)
 p=OUT/'impact.json';c.write(p,plan(out))
 c.stamp('recorded',c.sha(p))
if __name__=='__main__':main()

