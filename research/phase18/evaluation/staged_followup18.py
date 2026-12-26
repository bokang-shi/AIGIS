"""Post-selection uncertainty and attribution for high-value competing policies.

This second family was chosen after the initial policy scores were available.
Treat its intervals and tests descriptively. They cannot correct development selection.
"""
from staged_audit18 import *
P='preserve_full_high_both'
EXTRAS=(
 ('reorder',P),('union_open_gate',P),('union_discovery',P),('reorder','cap3'),('union_open_gate','cap3'),
 ('union_discovery','cap3'),('union_chosen','cap3'),('union_open_gate','union_chosen'),
 ('union_open_gate','reorder'),('union_discovery','union_open_gate'))
SUPPORT=(('direct_union','direct_only'),('chemical_combined','direct_only'),('chemical_combined','direct_union'),
 ('union_open_gate','direct_union'),('union_discovery','direct_union'),('reorder','direct_union'),
 ('union_chosen','direct_only'),('union_open_gate','direct_only'),('union_chosen','chemical_combined'))
def macro_paper(s,ranks,mask):
 """Equal contribution per positive paper then per positive query in a paper."""
 i=s.report_pair;ok=mask[i]
 ii=i[ok];source=s.study[ok]
 _,uniq=np.unique(sc._groups(ii,source),return_index=True);ii=ii[uniq];source=source[uniq]
 group=sc._groups(s.q[ii],source)
 _,ix=np.unique(group,return_index=True)
 y=s.y[ii]
 info={}
 for k,x in ranks.items():
  a=sc._query_metrics(len(ix),group,y,x[ii])['map10_all'];v=np.isfinite(a)
  info[k]=sc._weighted_mean(a[v],source[ix[v]])if v.any()else np.nan
 return info
def assess(s,boot=2000):
 scope=PRIMARY(s.name);subsets={scope:s.scopes[scope]}
 if s.name in HELD:
  extra=exposures.panels(s)
  subsets.update(held_only=s.scopes['held_only'],same_study_positive=dual_active(s))
  subsets.update({k:extra[k] for k in ('cross_bank_clean','both_banks_unseen','both_banks_positive','cross_component_unseen','domain_component_distinct') if k in extra})
 elif s.name==SUP:
  subsets.update(exact=s.scopes['exact'],**{k:v for k,v in morphology(s).items()if k in ('direct_low','direct_high')})
 elif s.name=='offaxis':
  subsets.update(absent_and_novel=exposures.chronology(s)['absent_and_novel'],exclude_grant=s.scopes['exclude_grant'],novel_focus=s.scopes['novel_focus'])
 elif s.name=='offaxis_natural':subsets.update(exclude_grant=s.scopes['exclude_grant'])
 comparisons=SUPPORT if s.name==SUP else EXTRAS
 methods=list(dict.fromkeys(k for pair in comparisons for k in pair))
 z,meta=predictions(s,policies=tuple(dict.fromkeys(MAIN+tuple(methods))))
 orders={k:z[k]for k in methods}
 ranks={k:sc._pair_rank(v,s.q,s.t)for k,v in orders.items()}
 output=[];unc=[];folds=[]
 for label,mask in subsets.items():
  g=group(s,label,mask,orders,ranks);paper=macro_paper(s,ranks,mask)
  scores={v['policy']:v for v in g['summary']}
  pairs,ci=paired(s,g,comparisons,label,boot,True,False,SEED+229*PANELS.index(s.name))
  if s.name in HELD:folds.extend(fold_metrics(s,g))
  if label==scope:
   cluster=s.component if s.name in HELD else links(s.n,g['q'][g['rp']],g['documents'],s.scaffold)
   for r in ci:
    if r['metric']!='map_all'or r['block']!='component':continue
    change=g['stats'][r['method']]['ap']-g['stats'][r['comparator']]['ap'];valid=np.isfinite(change)
    effect=np.bincount(inverse(cluster[valid]),weights=change[valid])
    p,k=conditional_sign(effect,seed=55131+comparisons.index((r['method'],r['comparator'])))
    r.update(p_raw=p,informative_blocks=k)
  for row in pairs:
   a=row['method'];b=row['comparator']
   row.update(macro_study_change=paper[a]-paper[b],macro_study=paper[a],macro_protein_change=scores[a]['macro_protein_A']-scores[b]['macro_protein_A'],
    macro_protein=scores[a]['macro_protein_A'],proteins_hit=scores[a]['active_proteins_hit'],
    delta_proteins=scores[a]['active_proteins_hit']-scores[b]['active_proteins_hit'])
  unc+=ci;output+=pairs
 return output,unc,folds,meta
def run_followup():
 root=out_dir(DEST/'followup')
 original=json.loads((DEST/'staged/audit.json').read_text('utf8'))
 records={r['panel']:r for r in original['receipts']}
 main=[];intervals=[];folds=[]
 for name in HELD+(SUP,'offaxis','offaxis_natural','offaxis_c34_clean'):
  s=build(name)
  contrast,ci,fold,stamp0=assess(s)
  assert stamp0['prediction_sha']==records[name]['prediction_sha']
  main+=contrast;intervals+=ci;folds+=fold
  stamp(name,'follow-up paired comparisons',len(contrast))
 holm(intervals)
 tables=dict(contrasts=main,intervals=intervals,folds=folds)
 write_out(root,tables)
 logjson(root/'audit.json',dict(primary=sha(DEST/'staged/audit.json'),
    tables={k:sha(root/(k+'.tsv'))for k in tables},source=sha(Path(__file__)),post_selection=True))
if __name__=='__main__':run_followup()
