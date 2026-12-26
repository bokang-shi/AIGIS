"""Investigate direction and errors after the forecast and main comparisons are sealed."""
from assessment import *
EVALUATION='8a263cb9643fd6cf4485175439cdc1e8d9db7f0caefed7a19072481261e11e07'
def verified():
 z=c.item(c.pinned(OUT/'development.json',EVALUATION))
 c.pinned(CODE/'assessment.py',z['code']);c.insist(z['lock']==SEALED)
 return z
def auc(t,s):
 y=t.astype(bool)
 n=int(y.sum());m=len(y)-n
 if min(n,m)==0:return None
 return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m))
def paired_groups(a,h,v,values):
 # Use only known measured outcomes. A compound outside the emitted
 # candidate set cannot provide an observed sign-discrimination comparison.
 selected=h.rows[a.q]&v
 j,doc,ep=a.event.T
 allowed=selected[j]
 groups=np.column_stack((doc[allowed],a.t[j[allowed]],ep[allowed]))
 _,g=np.unique(groups,axis=0,return_inverse=True);g=g.ravel()
 sq=np.argsort(g,kind='stable');bins=np.split(j[allowed][sq],np.where(np.diff(g[sq]))[0]+1)
 stats={}
 for name,score in values.items():
  y=a.y[selected];p=score[selected]
  strata=[auc(a.y[k],score[k])for k in bins]
  ok=[x for x in strata if x is not None]
  stats[name]=dict(total=int(len(p)),positives=int(y.sum()),auc=auc(y,p),matched=int(len(ok)),
    macro=float(np.mean(ok))if ok else None)
 return stats
def disclosure(a,b,h):
 ix=a.locations;ids=b.matrix[ix,:30]
 active=(a.y==1)
 match=ids[a.q]==a.t[:,None]
 known=match.any(1);place=match.argmax(1)
 fields={}
 for key in ('reported','conditional','share','positive'):
  fields[key]=b.estimated[key][ix][a.q,place]
 fields['expected']=fields['reported']*fields['conditional']
 fields['source_priority']=1./(1.+place)
 known_order=orders(b,a,'direct_raw')
 fields['historical_rank']=(known_order[a.q]==a.t[:,None])@(1./np.arange(1.,11.))
 models,names=load();null=np.zeros_like(fields['conditional'])
 for start in range(0,a.n,768):
  sl=slice(start,start+768);test=a.lookup[sl]
  f=route.evidence.design(*packet(b.history,test));full=np.zeros_like(f.ids,'f')
  full[f.q,f.j]=models['control_sign'].predict(f.candidate,num_threads=1)
  use=(a.q>=start)&(a.q<start+len(test));null[use]=full[a.q[use]-start,place[use]]
 fields['conditional_null']=null
 report=paired_groups(a,h,known,fields)
 baseline=arrays(a,orders(b,a,REF))
 slots=np.flatnonzero(h.hit)
 available=match[:,:10].any(1)
 secondary=known&~available
 outside=~known
 scarce=b.history.count[a.t]<=10
 temporal=(match[:,20:].any(1))
 mapped=b.history.available[a.t]
 unique=temporal&~available&~match[:,10:20].any(1)
 strata=dict(all=np.ones(len(active),bool),chemical=available,union=known,missed=outside,extra=secondary,
      temporal=temporal,temporal_only=unique,sparse=scarce,recent=a.old,absent=~a.old,ineligible=~mapped)
 arms={}
 for key in (REF,FIXED,'fixed_replace_first','fixed_within','fixed_wide','fixed_null_sign','fixed_exposure','fixed_rank','direct_raw','direct_calibrated'):
  point=arrays(a,orders(b,a,key));summary={}
  for group,use in strata.items():
   yes=h.hit&use;no=h.weak&use
   summary[group]=dict(reachable=int(yes.sum()),assayed_weak=int(no.sum()),recovered=int((yes&point.active).sum()),
      weak=int((no&point.weak).sum()),gain=int((yes&point.active&~baseline.active).sum()),lost=int((yes&~point.active&baseline.active).sum()))
  arms[key]=summary
 return dict(sign=report,classes=arms)
def analysis(b,a):
 h=axis(a,a.mask[DEFAULT])
 canonical=arrays(a,orders(b,a,REF))
 base=arrays(a,orders(b,a,FIXED))
 blocks=boot(a.component,h.pos)
 checks={}
 selected=(REF,FIXED,PRIMARY,'fixed_within','fixed_rank','fixed_null_sign','fixed_null_share','fixed_exposure','fixed_replace_first',
  'fixed_no_protection','fixed_wide','fixed_conservative','fixed_weak','adapt_without_-0.5','adapt_control_-0.5',*ANCHORS)
 for key in selected:
  z=arrays(a,orders(b,a,key))
  new=h.hit&~a.old
  old=h.hit&a.old
  summary=dict(new=int(new.sum()),prior=int(old.sum()),recovered_new=int((z.active&new).sum()),
    recovered_prior=int((z.active&old).sum()),misses=int((new&~z.active).sum()),new_targets=int(np.unique(a.t[new&z.active]).size))
  per={}
  for tag,mask in [('new',new),('prior',old)]:
   good=np.zeros(a.n,bool);good[a.q[mask]]=True
   # Use whole-parent AP in this reporting subset, which can include a
   # second measured protein from the other stratum.
   if good.any():per[tag]=float(z.ap[good].mean())
  summary['whole_map']=per
  checks[key]=dict(status=summary,over_fixed=delta((z.ap-base.ap)[h.pos],blocks),
      over_history=delta((z.ap-canonical.ap)[h.pos],blocks))
 return dict(identity=receipts(a),comparison=checks,early=disclosure(a,b,h)if a.name=='supported_late'else None)
def main():
 report=verified()
 b=signed();tested={};a=[];indices=[]
 for name in PANELS:
  surface=population(b,name);check=analysis(b,surface)
  c.insist(check['identity']==report['panels'][name]['receipts'])
  tested[name]=check
  a.append(surface);indices.append(surface.locations[surface.mask[DEFAULT]&surface.query])
 role=np.concatenate([np.full(len(ix),n)for n,ix in enumerate(indices)])
 src=np.concatenate(indices)
 role_auc={k:auc(role,b.estimated[k][src])for k in route.PREFERENCE}
 p=OUT/'analysis.json';c.write(p,dict(source=EVALUATION,script=c.sha(Path(__file__)),roles=role_auc,panels=tested))
 c.stamp('sealed',c.sha(p))
 w=tested['supported_late'];print('utility and sign',w['early']['sign']);print('classification AUC',role_auc)
 for key in (FIXED,'fixed_replace_first','fixed_within','fixed_rank','fixed_null_sign'):
  v=w['comparison'][key];print(key,v['over_history'],v['status'],w['early']['classes'][key]['extra'])
if __name__=='__main__':main()

