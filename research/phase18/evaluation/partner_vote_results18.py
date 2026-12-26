"""Common Independent Prediction with separate linked and unlinked slots.

Exploratory follow-up after seeing the initial broad partner failure on
family1. Both cohorts use the same rules. No per-query evaluation input is
an argument to an inference function.
"""
from partner_seats_test18 import *
from partner_vote18 import ballots,save_slots,independent,VOTE_KEYS
from partner_service18 import digest
from score18 import _pair_rank,_query_metrics
CODE_V=('partner_vote18','partner_vote_results18','partner_seats18','partner_domain_read18','partner_seats_test18','partner_domain18')
def predict(model,base,args,votes,historical):
 i,v,u,c=args
 if historical:u=c=None
 x=model.inputs(base,i,v,u,c)
 link='sharp'if historical else'eligible'
 method='two'if historical else'steady'
 connected=('report',link)
 # Main comparison keeps all direct IDs and retains the first identity
 # of either class of unsupported candidate.
 z=model.place(base,x,1,*connected)
 result=dict(incoming=base,linked=z)
 settings={k:(connected,(k,method))for k in VOTE_KEYS}
 settings['unlinked']=(None,('disjoint',method))
 settings['hold']=(connected,('disjoint','tail'if historical else 'reserve'))
 settings['one']=(connected,('disjoint','one'))
 settings['simple']=(connected,('disjoint','first'))
 settings['fixed']=(connected,('disjoint','two'))
 settings['loose']=(('coactive','prior' if historical else'scored'),('disjoint',method))
 settings['both_matched']=(('matched',link),('matched',method))
 settings['linked_shuffle']=(('matched',link),('disjoint',method))
 settings['linked_similarity']=(('similarity',link),('disjoint',method))
 settings['linked_multiview']=(('multiview',link),('balanced',method))
 settings['linked_exposure']=(('exposure',link),('disjoint',method))
 settings['beyond']=(('multiview',link),('disjoint',method))
 rng=np.random.default_rng(80405);rep=np.r_[rng.integers(len(base),size=34),0,0,len(base)-1]
 donors=np.bincount(model.g[base].ravel(),minlength=3)
 agree={};masks={};controls={}
 def shield(key,arm):
  if arm is None:return base
  if arm not in controls:
   if key==1:controls[arm]=model.place(base,x,1,*arm)
   else:controls[arm]=save_slots(base,x,model.g,votes[arm[0]],arm[1])
  return controls[arm]
 controls[connected]=z
 for k,(linked,unlinked)in settings.items():
  a=shield(1,linked);b=shield(0,unlinked)
  out=np.where(model.g[base]==0,b,a)
  sm.same(model.g[base],model.g[out])
  sm.same(out[model.known[base]],base[model.known[base]])
  sm.same(out[:,0],base[:,0])
  p=independent(model,base[rep],i[rep],v[rep],None if u is None else u[rep],None if c is None else c[rep],linked=linked,unlinked=unlinked)
  sm.same(p,out[rep])
  result[k]=out
  if k in VOTE_KEYS or k in ('both_matched','linked_similarity','linked_shuffle','linked_exposure','beyond','linked_multiview'):
   keep=(out[:,:,None]==base[:,None,:]).any(2)
   assert np.all((~keep).sum(1)<=6)
   current=dict(kept=sm.stamp(keep),positions=sm.stamp(out[keep].astype('i4')),changed=count((~keep).any(1)),displaced=count(~keep))
   if not agree:agree=current
   if current!=agree:
    # Not every linked donor has enough linked candidates. Only compare
    # the masks within a given fixed linked arm.
    assert k not in VOTE_KEYS
    masks[k]=current
 assert len(result)==len(settings)+2
 return result,dict(choices=settings,check=agree,differences=masks,batch=sm.stamp(rep),counts=donors.tolist(),gate=connected,step=method)
def results(s,role,m,ctrl,o,slate):
 z=observations(s);files={}
 incoming=o['incoming']
 refs=['incoming','linked','prior','matched','similarity','both_matched','linked_shuffle','linked_similarity','linked_exposure']
 primary=[('disjoint',k)for k in refs]
 extras=[(k,'incoming')for k in ('linked','balanced','blend','tandem','hold','one','simple','fixed','beyond','loose','unlinked','linked_multiview')]
 extras+=[('blend','blend_matched'),('tandem','tandem_matched'),('balanced','prior'),('blend','prior'),('balanced','linked')]
 if role!='historical':
  for key in ('breadth','teacher','corrected'):
   if key==REFERENCES[role]:continue
   o[key]=ctrl[key]
   extras.extend((k,key)for k in ('disjoint','balanced','blend'))
 core=primary[:5]+[('balanced','incoming'),('blend','incoming'),('hold','incoming'),('linked','incoming')]
 tests=primary+extras
 files['scores']=[]
 for k,v in o.items():
  met=metrics0(s,v,z)
  h=(v[:,:,None]==incoming[:,None,:]).any(2)
  files['scores'].append(dict(panel=s.name,method=k,changed=count((~h).any(1)),slots=count(~h),**met))
 frame=pd.DataFrame(files['scores'])
 print(s.name,role,flush=True)
 print(frame[['method','map10','A','W','DA','TA','TW','targets','dual']].round(6).to_string(index=False),flush=True)
 scopes=[('all',s.scopes['all'],tests),('held_only',s.scopes['held_only'],core),
   ('cross_component_unseen',exposures.held_opposite(s)[1]['cross_component_unseen'],core)]
 if s.name=='prot0':
  acc=assets()[1]['acc']
  ok=(level(s.n,s.q[(s.y==1)&(acc[s.t]=='P03951')])==0)
  scopes.append(('without_P03951_active_queries',ok[s.q],core))
 files['map']=[];files['hits']=[];files['targets']=[];files['sign']=[];files['dual']=[];files['strict']=[]
 for tag,valid,trial in scopes:
  orders={k:v for k,v in o.items()if any(k in pair for pair in trial)}
  files['map']+=compare(s,tag,valid,orders,trial)
  files['hits']+=hit_uncertainty(s,tag,valid,orders,trial)
  files['targets']+=attribution_by_target(s,tag,valid,orders,trial)
  if tag in ('all','held_only'):files['sign']+=discrimination(s,tag,valid,orders,core)[0]
  memory()
 h={k:quantities(s,z,v)for k,v in o.items()if any(k in pair for pair in core)}
 files['strict']+=strict_dual(s,o,z,h,core)
 for k,b in core:files['dual']+=contrast(s,z,h[k],h[b],k,b)
 files['coverage']=[]
 q=s.q;t=s.t;y=s.y
 original=_pair_rank(incoming,q,t)>0
 ref=_pair_rank(slate,q,t)
 for method in ('disjoint','balanced','blend','matched','prior','linked'):
  assessed=_pair_rank(o[method],q,t)>0
  for group in (0,1):
   eligible=m.g[t]==group
   for positive in (1,0):
    mask=eligible&(y==positive)
    gain=mask&assessed&~original
    lost=mask&~assessed&original
    w=level(N,t,gain.astype(int)-lost.astype(int))
    j=np.argsort(-np.abs(w),kind='stable')
    files['coverage'].append(dict(panel=s.name,role=group,active=positive,method=method,n=count(mask),
      before=count(original&mask),after=count(assessed&mask),gains=count(gain),lost=count(lost),
      before_targets=len(np.unique(t[original&mask])),after_targets=len(np.unique(t[assessed&mask])),
      new_outside160=count(gain&(ref==0)),new_targets=len(np.unique(t[gain&(ref==0)])),
      marginal=int(w.sum()),first=str(assets()[1]['acc'][j[0]])if w[j[0]]else'',largest=int(w[j[0]]),
      after_largest=int(w.sum()-w[j[0]]),after_three=int(w.sum()-w[j[:3]].sum())))
 return files
def campaign(name,extended):
 s,m,ctrl,args,slate,proof=endpoints(name,extended)
 roles=['extended']if extended else['historical','keep']
 paths=OUT/name/'domain/vote'
 proof['code']={k+'.py':sm.sha(H/(k+'.py'))for k in CODE_V}
 eligible=[]
 for role in roles:
  dest=paths/role;f=dest/'ready.json'
  if f.exists():
   item=sm.load(f)
   assert item['inputs']==proof and item['incoming']==REFERENCES[role]
   for k,h in item['output'].items():assert sm.sha(dest/k)==h
   marker('verified',name,role,sm.sha(f))
  else:eligible.append(role)
 if not eligible:return
 m.inputs(ctrl[REFERENCES[eligible[0]]],*args)
 votes=ballots(m,*args[:2]);marker(name,'selected',len(votes))
 for role in eligible:
  dest=paths/role;f=dest/'ready.json';dest.mkdir(parents=True,exist_ok=True)
  incoming=ctrl[REFERENCES[role]]
  o,params=predict(m,incoming,args,votes,role=='historical')
  marker(name,role,'issued',len(o))
  files=results(s,role,m,ctrl,o,slate)
  hashes={}
  for k,rows in files.items():
   file=dest/(k+'.tsv');tsv(file,rows);hashes[file.name]=sm.sha(file)
  sm.dump(f,dict(inputs=proof,role=role,incoming=REFERENCES[role],params=params,
      forecasts={k:sm.stamp(x.astype('i4'))for k,x in o.items()},output=hashes))
  marker(name,role,'committed',sm.sha(f))
  del files,o;gc.collect()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('names',nargs='+',choices=tuple(SOURCES));p.add_argument('--extended',action='store_true')
 opt=p.parse_args()
 for name in opt.names:campaign(name,opt.extended);gc.collect()
