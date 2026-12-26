"""Independent scoring of evidence-dependent decisions, preserving earlier records.

No switching implementation is imported. Results are always compared on the
same signed queries, observed signs and original unknown occupied positions.
"""
from staged_audit18 import *
from staged_omission18 import summarize as omission
from staged_discrimination18 import raw_fields
from staged_followup18 import macro_paper
PRE='preserve_full_high_both'
REFS=('direct_only','direct_union','receiver',PRE,'chemical_combined','union_chosen','union_open_gate','reorder','cap3')
ROOT=OUT/'policy_audit'
NAMES=HELD+(SUP,'offaxis','offaxis_c34_clean','offaxis_natural')
def original(s):
 pre=json.loads((H/'admission_sources.json').read_text('utf8'))
 path=PUB/f'results/staged/{s.name}.npz'
 assert sha(path)==pre['original_orderings'][s.name]
 assert sha(PUB/f'journal/staged_{s.name}.json')==pre['releases'][s.name]
 d=load(path,*REFS,'query_origin','fold','axis_sha256','source_sha')
 assert np.array_equal(d['query_origin'],s.back)
 assert str(d['source_sha'])==s.source and str(d['axis_sha256'])==FULL
 return {k:d[k]for k in REFS},d['fold']
def registered(s,version):
 if version not in ('switchpilot','switch'):raise ValueError('unknown stage')
 name=s.name
 archive=PUB/f'results/{version}/{name}.npz'
 tag=version+'_'+name
 info=journal(tag,archive)
 d=load(archive);base,fold=original(s)
 assert info['source']==dict(panel=name,bank=s.details['fit'],fit=s.details['fit_sha'],source=s.source,axis=FULL)
 assert info['spec']['source']==sha(PUB/f'journal/staged_{name}.json')
 assert (info['spec']['decisions']is None)==(version=='switchpilot')
 for k,h in info['files'].items():
  rel=Path(k.replace('\\','/'))
  assert rel.parts[0]=='publication'and '..'not in rel.parts and sha(BASE/rel)==h
 assert str(d['axis_sha256'])==FULL and str(d['source_sha'])==s.source
 assert np.array_equal(d['query_origin'],s.back) and np.array_equal(d['fold'],fold)
 if name in HELD:assert np.array_equal(fold,s.fold)
 old=raw_fields(s)
 union=old['union_ids'].reshape(s.n,24)
 receivers=old['ids'].reshape(s.n,24)
 lookup=np.column_stack((union,receivers,base['receiver'],base[PRE],base['chemical_combined']))
 policies={};category={}
 for k,v in d.items():
  if v.shape!=(s.n,10)or v.dtype.kind not in 'iu':continue
  if k in base:
   assert np.array_equal(v,base[k]);continue
  v=sc._top(v,s.n,AXIS)
  only=True
  for j in range(0,len(v),1024):
   span=slice(j,j+1024)
   includes=(v[span,:,None]==union[span,None,:]).any(2)
   if not includes.all():
    only=False
    assert (v[span,:,None]==lookup[span,None,:]).any(2).all(),k
  occupied=s.direct[v]
  if k not in info['spec']['config'] and k.startswith(('protect_','place_')):
   assert np.array_equal(occupied,s.direct[base[PRE]])
   if k.startswith('protect_'):assert np.array_equal(v[occupied],base[PRE][occupied])
   else:assert only
   assert k.split('_',1)[1]in info['spec']['config']
  else:
   assert k in info['spec']['config']and only
   assert ((~occupied).sum(1)<=info['spec']['config'][k]['cap']).all()
  category[k]='union24'if only else'fixed_positions_or_control'
  policies[k]=v
 if not policies:raise ValueError('no new signed policy')
 spec=dict(stage=version,panel=name,prediction=sha(archive),receipt=sha(PUB/f'journal/{tag}.json'),
    input=sha(PUB/f'results/staged/{name}.npz'),source=s.source,gate=GATE_SHA,folds=s.details.get('fold_sha',''),
    job=info.get('job',''),policy_membership=category)
 return policies,base,spec
def masks(s):
 keys={PRIMARY(s.name):s.scopes[PRIMARY(s.name)]}
 if s.name in HELD:
  more=exposures.panels(s)
  keys.update({k:more[k]for k in ['cross_bank_clean','both_banks_unseen','cross_component_unseen',
   'domain_component_distinct','both_banks_positive']})
  keys.update(held_only=s.scopes['held_only'],direct_only=s.scopes['direct_only'],same_study_positive=dual_active(s))
  for k in ['all','held_only','both_banks_unseen','same_study_positive']:
   keys[k+'_fold4']=keys[k]&(s.fold[s.q]==4)
   keys[k+'_search']=keys[k]&(s.fold[s.q]!=4)
 elif s.name==SUP:
  keys.update(exact=s.scopes['exact'],novel=s.scopes['novel'],**morphology(s))
 elif s.name in OFF:
  keys.update({k:v for k,v in s.scopes.items()if k in ['exclude_grant','novel_focus','focus','novel_no_assembly']})
  if s.name=='offaxis':keys.update(exposures.chronology(s))
 return {k:v for k,v in keys.items()if v.any()}
def clusters(s,subset):
 if s.name in HELD:return s.component
 good=subset[s.report_pair]
 return links(s.n,s.q[s.report_pair[good]],s.study[good],s.scaffold)
def quick(s,order,r,q,t,y,scope,eligible):
 hit=r>0;active=y==1;w=~active;win=hit&active;negative=hit&w
 direct=s.direct[t]
 score=sc._query_metrics(s.n,q,y,r);positive=score['active']>0
 num=level(AXIS,t[win]);den=level(AXIS,t[active])
 profile=order[eligible]
 return dict(panel=s.name,scope=scope,queries=count(eligible),measured=len(np.unique(q)),positive=count(positive),A=count(active),W=count(w),
  A10=count(win),W10=count(negative),D_A10=count(win&direct),T_A10=count(win&~direct),
  D_W10=count(negative&direct),T_W10=count(negative&~direct),A_proteins=count(den),A_proteins_hit=count(num),
  macro_protein=sc._avg(num[den>0]/den[den>0]),map_all=sc._avg(score['map10_all'][positive]),
  map_capped=sc._avg(score['map10'][positive]),hit1=sc._avg(score['hit1'][positive]),recall10=sc._avg(score['recall10'][positive]),
  t_slots=count(~s.direct[profile]),off_axis_slots=count(~s.legacy[profile]),unknown=10*count(eligible)-count(hit))
def panel_audit(s,version,boot):
 tests,base,spec=registered(s,version)
 order={**base,**tests};ranks={k:sc._pair_rank(v,s.q,s.t)for k,v in order.items()}
 result=[];omit=[];comparisons=[];unc=[];observed={}
 sub=masks(s)
 for k,keep in sub.items():
  q=s.q[keep];t=s.t[keep];y=s.y[keep]
  eligible=level(s.n,q)>0
  if k in ['all','all_fold4','all_search']:
   eligible=np.ones(s.n,bool)if k=='all'else (s.fold==4 if k.endswith('_fold4')else s.fold!=4)
  observed[k]={}
  for pol,v in order.items():
   row=quick(s,v,ranks[pol][keep],q,t,y,k,eligible)
   row.update(policy=pol,source=version if pol in tests else'staged')
   result.append(row);observed[k][pol]=row
 baseline='direct_only'if s.name==SUP else PRE
 # Select high-impact comparisons to describe after the scores were available.
 # No evaluation outcome changes any decision or is fed back to a fitted model.
 chosen_scopes=[PRIMARY(s.name)]
 if s.name in HELD:
  chosen_scopes+=['all_fold4','held_only','same_study_positive','both_banks_unseen','both_banks_unseen_fold4','cross_component_unseen']
 elif s.name=='offaxis':chosen_scopes+=['exclude_grant','absent_and_novel','novel_focus']
 elif s.name=='offaxis_natural':chosen_scopes+=['exclude_grant']
 elif s.name==SUP:chosen_scopes+=['exact','direct_low']
 def leaders(scope):
  z=observed[scope]
  return [max(tests,key=lambda k:(z[k]['map_all'],z[k]['A10'])),max(tests,key=lambda k:(z[k]['A10'],-z[k]['W10']))]
 selected=leaders(PRIMARY(s.name))
 selected.extend(k for k in tests if k in ('joint_evidence','portfolio','discovery','breadth','response','protect_unknown','transfer_selective'))
 if s.name in HELD:selected+=leaders('held_only')+leaders('both_banks_unseen')
 selected=list(dict.fromkeys(selected))
 for key in chosen_scopes:
  if key not in sub:continue
  keep=sub[key];which=list(dict.fromkeys(selected+leaders(key)))
  refs=[baseline]
  if key==PRIMARY(s.name):
   refs+=['direct_union','chemical_combined']if s.name==SUP else ['reorder','union_open_gate']
  comparisons0=[(k,v)for k in which for v in refs]
  outgroup={k:order[k]for k in which+refs}
  data=group(s,key,keep,outgroup,ranks)
  extra=macro_paper(s,{k:ranks[k]for k in outgroup},keep)
  summary,ci=paired(s,data,comparisons0,key,boot,True,False,SEED+117)
  for r in summary:r['macro_study_delta']=extra[r['method']]-extra[r['comparator']]
  comparisons+=summary;unc+=ci
  if key in ('both_banks_unseen','cross_component_unseen','both_banks_unseen_fold4','absent_and_novel','held_only')or key==PRIMARY(s.name):
   g=clusters(s,keep)
   for policy in tests:
    nboot=boot if policy in which else 0
    omit+=omission(s.name,key,policy,baseline,s.q[keep],s.t[keep],s.y[keep],ranks[policy][keep],ranks[baseline][keep],g,nboot)
 return spec,dict(scores=result,contrasts=comparisons,intervals=unc,omissions=omit)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['switchpilot','switch'],default='switch')
 ap.add_argument('panels',nargs='*');ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--strict',action='store_true')
 opt=ap.parse_args()
 for name in opt.panels or NAMES:
  if name not in NAMES:raise ValueError(name)
  if not (PUB/f'journal/{opt.stage}_{name}.json').exists():
   if opt.strict:raise FileNotFoundError(name)
   continue
  s=build(name)
  spec,results=panel_audit(s,opt.stage,opt.bootstrap)
  dst=out_dir(ROOT/opt.stage/name);write_out(dst,results)
  spec.update(axis=FULL,code=sha(Path(__file__)),bootstrap=opt.bootstrap,files={k:sha(dst/(k+'.tsv'))for k in results if results[k]})
  logjson(dst/'audit.json',spec)
  rows=[r for r in results['scores']if r['source']==opt.stage and r['scope']==PRIMARY(name)]
  best=sorted(rows,key=lambda x:x['map_all'],reverse=True)[:3]
  stamp(name,len(rows),[(v['policy'],round(v['map_all'],6),v['A10'],v['W10'])for v in best])
if __name__=='__main__':main()
