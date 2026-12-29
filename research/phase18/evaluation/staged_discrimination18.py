"""Conditional development diagnostics on returned, explicitly measured candidates.

These rows condition on shortlist inclusion and assay coverage. Neither this script
nor the reported metrics substitute unreported outcomes for measured weak labels.
"""
from staged_audit18 import *

def raw_fields(s):
 name=s.name
 if name=='offaxis_bdb':raise ValueError('this challenge is ineligible for learned admission')
 path=PUB/f'results/staged/{name}_confidence.npz'
 journal(f'staged_{name}',path)
 d=load(path)
 assert np.array_equal(d['query_origin'],s.back)
 assert d['fields'].tolist()==['reported','conditional','recovered']
 assert np.array_equal(d['fold'],s.fold if s.name in HELD else np.full(s.n,5))
 for k in ('','union_'):
  ids=d[k+'ids'];scores=d['values'if not k else 'union_scores']
  assert ids.shape==(s.n,2,12)and scores.shape==(s.n,2,12,3)
  sc._top(ids.reshape(s.n,-1),s.n,AXIS)
  assert s.direct[ids[:,0]].all()and not s.direct[ids[:,1]].any()
  assert np.isfinite(scores).all()and scores.min()>=0 and scores.max()<=1
 assert np.array_equal(d['ids'][:,1],d['union_ids'][:,1])
 assert np.array_equal(d['values'][:,1],d['union_scores'][:,1])
 return d
def diagnostic(s,ids,scores,side,scope,within):
 selected_direct=side!='transfer'
 pair=within&(s.direct[s.t]==selected_direct)
 if not pair.any():return []
 q=s.q[pair];t=s.t[pair];y=s.y[pair]
 rank=sc._pair_rank(ids,q,t);m=rank>0
 labels=y[m];hit=labels==1
 pred=scores[q[m],rank[m]-1].astype('f8');strength,cond,retr=pred.T
 combined=.58*strength*cond+.42*retr
 risk=.58*strength*(1-cond)+.42*np.maximum(strength-retr,0)
 signals=dict(rank_order=-rank[m],reported=strength,conditional=cond,recovered=retr,decision_active=combined,decision_margin=combined-risk)
 out=[]
 for name,x in signals.items():
  auc=sc._roc(labels,x)
  qt=sc._group_auc(labels,x,q[m])[0]if m.any()else {}
  tg=sc._group_auc(labels,x,t[m])[0]if m.any()else {}
  out.append(dict(panel=s.name,scope=scope,source=side,score=name,
    A=count(y==1),W=count(y==0),A12=count(hit),W12=count(~hit),proteins12=len(np.unique(t[m])),
    active_fraction=sc._avg(labels),score_active=sc._avg(x[hit]),score_weak=sc._avg(x[~hit]),
    measured_auc=auc,measured_ap=sc._pr(labels,x),target_auc=tg.get('mean',np.nan),dual_targets=tg.get('groups',0),
    query_auc=qt.get('mean',np.nan),dual_queries=qt.get('groups',0),
    conditional_brier=sc._avg((labels-x)**2)if name=='conditional'else np.nan))
 return out
def run_diagnostics(names,dest,strict=False):
 rows=[];audit=[];ceilings=[];missing=[]
 import staged_oracle18 as bounds
 for name in names:
  if name=='offaxis_bdb':continue
  if name not in PANELS:raise ValueError(name)
  if not (PUB/f'journal/staged_{name}.json').exists():
   if strict:raise FileNotFoundError(name)
   missing.append(name);continue
  s=build(name);orders,meta=predictions(s)
  data=raw_fields(s)
  scopes={PRIMARY(name):s.scopes[PRIMARY(name)]}
  if name in HELD:scopes.update({k:v for k,v in exposures.panels(s).items()if k in ('cross_bank_clean','both_banks_unseen','both_banks_positive')})
  if name in HELD:scopes['same_study_positive']=dual_active(s)
  if name=='offaxis':
   scopes.update({k:s.scopes[k]for k in ('novel','novel_focus','exclude_grant')})
   scopes['absent_and_novel']=exposures.chronology(s)['absent_and_novel']
  for scope,mask in scopes.items():
   for k,side,c in [('','direct',0),('','transfer',1),('union_','selected_union',0)]:
    rows+=diagnostic(s,data[k+'ids'][:,c],data['union_scores' if k else 'values'][:,c],side,scope,mask)
   if name in HELD+(SUP,)and scope!='both_banks_unseen':
    ids=data['union_ids'].reshape(s.n,-1)
    # The learned direct union has its own boundary. It is never compared
    # against an upper bound computed from a different direct stream.
    ctrl=dict(direct_only=orders['direct_union'],tail3=orders['union_tail3'],cap3=orders['union_chosen'])
    for row in bounds.summarize(s,ids,ctrl,scope,mask):
     if row['kind']=='frozen_baseline':
      row.update(rule=dict(direct_only='direct_union',tail3='union_tail3',cap3='union_chosen')[row['rule']],kind='decision')
     ceilings.append(dict(stream='selected_union',**row))
  audit.append(dict(panel=s.name,**meta,confidence_sha=sha(PUB/f'results/staged/{name}_confidence.npz')))
  stamp(name,'conditional diagnostics',len(rows))
 dest=out_dir(dest)
 if rows:tsv(dest/'conditional.tsv',rows)
 if ceilings:tsv(dest/'union_ceilings.tsv',ceilings)
 logjson(dest/'conditional.json',dict(receipts=audit,gate=GATE_SHA,missing=missing,code=sha(Path(__file__)),
   note='Preselected candidate labels only. Never represent unreported entries as measured negatives.'))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('panels',nargs='*')
 ap.add_argument('--strict',action='store_true');ap.add_argument('--out',type=Path,default=DEST/'conditional')
 opts=ap.parse_args()
 run_diagnostics(opts.panels or PANELS,opts.out,opts.strict)
