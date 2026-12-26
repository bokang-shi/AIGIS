"""Protocol-matched effects, study sensitivity and score discrimination."""
from rank_spatial_eval18 import *
from rank_cohort_weight18 import setup,diagnostic
from rank_frequency_data18 import BACKGROUND
from rank_weighted18 import RULES
from coactive18 import cluster
import csv

def anchors(s,ix,proof):
 path=STORE/f'live_{s.name}.npz'
 meta=next(q for q in sm.load(H/'rank_weighted.json')['panels']if q['scope']==s.name)
 assert meta['history']['card']==BACKGROUND and meta['history']['archive']==proof['archive']
 assert meta['rankings']==sha(path)
 z=load(path,*RULES,'query_origin','source_sha','axis_sha256')
 sm.same(z.pop('query_origin'),ix)
 assert str(z.pop('axis_sha256'))==FULL and str(z.pop('source_sha'))==s.source
 assert all(sm.stamp(v.astype('i4'))==meta['parity'][k]for k,v in z.items())
 return z

def group_auc(y,r,idx):
 # Censored top-ten discrimination. Every unreturned measured target is
 # tied below rank ten. Unmeasured targets do not take part in the test.
 bins=11;score=np.where(r==0,0,bins-r)
 assert np.all((score>=0)&(score<bins))
 count=(idx.max()+1)*bins
 def hist(mask):
  rows=bins*idx[mask]+score[mask]
  return np.bincount(rows,minlength=count).reshape(-1,bins)
 a=hist(y==1);w=hist(y==0)
 pos=a.sum(1);neg=w.sum(1);both=(pos>0)&(neg>0)
 u=(a*(w.cumsum(1)-.5*w)).sum(1)
 auc=u[both]/(pos[both]*neg[both])
 gap=w[both,0]/neg[both]-a[both,0]/pos[both]
 return both,auc,gap

def discrimination(s,tag,eligible,orders,tests):
 # One observation per source document and eligible molecule-target pair.
 good=eligible[s.report_pair]
 p=s.report_pair[good];docs=s.study[good]
 _,j=np.unique(sc._groups(p,docs),return_index=True)
 p=p[j];docs=docs[j];t=s.t[p];y=s.y[p]
 index=sc._groups(docs,t)
 _,rep=np.unique(index,return_index=True)
 comp=clusters(s,eligible)[s.q[p]]
 assert len(np.unique(np.column_stack([index,comp]),axis=0))==len(rep)
 true=group_auc(y,np.zeros(len(y),'i4'),index)[0]
 if not true.any():return [],[]
 subjects=t[rep][true];study=docs[rep][true]
 units=comp[rep][true]
 weight=1./np.bincount(inverse(study))[inverse(study)]
 weights=np.column_stack([weight,1./np.bincount(inverse(subjects))[inverse(subjects)]])
 acc=assets()[1]['acc']
 forecasts={};summaries=[]
 for k,z in orders.items():
  r=sc._pair_rank(z,s.q,s.t)[p]
  both,auc,gap=group_auc(y,r,index)
  sm.same(both,true)
  forecasts[k]=(auc,gap)
  if s.name=='offaxis':
   for target in np.unique(subjects):
    choose=subjects==target
    s_ok=(t==target)&true[index]
    summaries.append(dict(panel=s.name,scope=tag,method=k,protein=str(acc[target]),studies=count(choose),
        active=count(s_ok&(y==1)),weak=count(s_ok&(y==0)),active10=count(s_ok&(y==1)&(r>0)),
        weak10=count(s_ok&(y==0)&(r>0)),auc=auc[choose].mean(),gap=gap[choose].mean()))
 rows=[]
 for dst,src in tests:
  for i,label in enumerate(('AUROC','recovery_minus_weak')):
   a=forecasts[dst][i];b=forecasts[src][i]
   dif=a-b
   for j,name in enumerate(('study','protein')):
    w=weights[:,j]
    delta,lo,hi=cluster(dif,units,w)
    rows.append(dict(panel=s.name,scope=tag,method=dst,reference=src,metric=label,weight=name,
      studies=len(np.unique(study)),proteins=len(np.unique(subjects)),study_targets=len(units),
      active=count(true[index]&(y==1)),weak=count(true[index]&(y==0)),groups=len(np.unique(units)),
      changed=count(np.abs(dif)>1.e-10),above=count(dif>1.e-10),below=count(dif< -1.e-10),
      value=np.average(a,weights=w),baseline=np.average(b,weights=w),delta=delta,lo=lo,hi=hi))
 return rows,summaries

def hit_uncertainty(s,tag,mask,orders,tests):
 v=clusters(s,mask)
 rows=[]
 hits={k:sc._pair_rank(r,s.q,s.t)>0 for k,r in orders.items()}
 for active,key in [(1,'active'),(0,'weak')]:
  k=mask&(s.y==active)
  tot=count(k);groups=v[s.q[k]]
  t=s.t[k]
  delta=np.column_stack([hits[a][k].astype(int)-hits[b][k].astype(int)for a,b in tests])
  lo,hi,n=paired_bounds(groups,np.ones(tot),delta)
  for j,(a,b)in enumerate(tests):
   effect=delta[:,j]
   change=level(AXIS,t,effect)
   total=float(effect.sum())
   top=np.argsort(-np.abs(change),kind='stable')
   rows.append(dict(panel=s.name,scope=tag,metric=key,method=a,reference=b,total=tot,clusters=n,targets=len(np.unique(t)),
     current=count(hits[a][k]),base=count(hits[b][k]),change=int(total),gain=count(effect>0),loss=count(effect<0),
     delta=total/tot,lo=lo[j],hi=hi[j],targets_up=count(change>0),targets_down=count(change<0),
     without_top=int(total-change[top[0]]),without_top2=int(total-change[top[:2]].sum())))
 return rows

def main():
 m=signature()
 files={k:[]for k in ('scores','targets','contrasts','retention','discrimination','discrimination_targets')};notes=[]
 for name in ELIGIBLE:
  s,ix,x,ctrl,scopes,proof,expected=challenge(name,m)
  proof['origin']=setup(x)
  actual=anchors(s,ix,proof['origin'])
  comparisons=predict(x,diagnostic)
  for key in RULES:
   sm.same(actual[key],comparisons.pop(key.replace('weighted_','common_')))
  scores,detail=score(s,ix,x,ctrl,scopes,expected,{**actual,**comparisons})
  files['scores']+=scores;files['targets']+=detail
  tests=[(k,r)for k in RULES for r in ('regional_discovery','main_confirmed','distinct','chemical_combined')]
  tests+=[('weighted_all',k+'_all')for k in ('rare','raw','static','balanced','no_teacher','no_chem','site','projected')]
  tests+=[('weighted_sign',k+'_sign')for k in ('raw','static','no_teacher','no_chem')]
  tests+=[('weighted_'+k,'common_'+k+'_unvetoed')for k in ('rapid','equal','sign')]
  tests+=[('weighted_all','common_unvetoed'),('weighted_rapid','weighted_all')]
  selected=set(k for pair in tests for k in pair)
  orders={k:full(s,ix,v)for k,v in {**actual,**ctrl,**comparisons}.items()if k in selected}
  del x,ctrl,comparisons,actual
  for key in ('identity','hard'):
   if key not in scopes:continue
   scope=scopes[key]
   files['contrasts']+=compare(s,key,scope,orders,tests)
   files['retention']+=hit_uncertainty(s,key,scope,orders,tests)
   disc,local=discrimination(s,key,scope,orders,tests)
   files['discrimination']+=disc;files['discrimination_targets']+=local
   stamp(name,key,len(tests),len(disc))
  proof['tests']=len(tests)
  notes.append(proof)
  del s,orders;gc.collect()
 tables={}
 for key,rows in files.items():
  f=H/f'weighted_{key}.tsv'
  tsv(f,rows);tables[key]=sha(f)
 logjson(H/'weighted_sources.json',dict(axis=FULL,guard=GATE_SHA,held=False,scope=ELIGIBLE,inputs=notes,
    parity=sha(H/'rank_weighted.json'),tables=tables,draws=dict(map=2400,hits=2400,discrimination=2800),
    code={k:sha(H/k)for k in ('rank_weighted_eval18.py','rank_cohort_weight18.py','rank_contrasts18.py','coactive18.py')}))
if __name__=='__main__':main()
