"""Group bootstrap from the locked kinase development scorer."""
from screen19 import *
def intervals(d,mats,comparisons):
 # Whole chemistry groups receive common resampling weights even when shared across studies.
 studies=d.study[:N];_,g=np.unique(d.group[:N],return_inverse=True);g=g.ravel();G=int(g.max())+1
 allrows=[]
 for k,metric in enumerate(['map10','hit1','auroc','hits','recall']):
  j=METRICS.index(metric);p=mats['mix'];valid=p[:,0]>0
  if metric!='hits':valid&=p[:,1]>0
  if metric=='auroc':valid&=p[:,0]>p[:,1]
  diff=np.column_stack([mats[a][:,j]-mats[b][:,j]for a,b in comparisons])
  rng=np.random.default_rng(3019)
  # Positive cluster multipliers keep small studies in every draw.
  weights=rng.exponential(size=(4096,G));data=[];expected=[]
  for study in STUDIES:
   mask=valid&(studies==study)
   aa=np.zeros((G,len(comparisons)));np.add.at(aa,g[mask],diff[mask])
   b=np.bincount(g[mask],minlength=G)
   data.append((weights@aa)/(weights@b)[:,None]);expected.append(diff[mask].mean(0))
  for cohort,draw,delta in [('equal_study',np.mean(data,0),np.mean(expected,0)),('pkis1',data[0],expected[0])]:
   lo,hi=np.quantile(draw,[.025,.975],axis=0)
   for i,(a,b)in enumerate(comparisons):
    allrows.append(dict(group=cohort,method=a,base=b,metric=metric,delta=delta[i],lo=lo[i],hi=hi[i]))
 return allrows
