"""Discrimination, registration and simultaneous recovery of active signs.
Candidate availability and measurement are development diagnostics only.
"""
from intercept_assess18 import *
from scipy.special import log_expit,expit
def evaluate():
 base,meta,ids,support,estimates,control,notes=assemble(effects=False)
 for name,pin in BENCH_HASH.items():assert sha(BANK/name)==pin
 a=bank();q=np.flatnonzero(meta['safe']);t=ids[q]
 ii=np.broadcast_to(q[:,None],t.shape);y=a['signed'][ii,t]
 inside=(t[:,:,None]==base[q,None,:]).any(2)
 assert int((y!=0).sum())==23327 and int((y>0).sum())==14950
 distant=a['sim'][q,None]<.5
 eligible=support[q]
 frames={k:transfers.link(v)for k,v in estimates.items()}
 keep=np.ones(t.shape,bool)
 scopes=dict(all=keep,distant=keep&distant,near=keep&~distant,displayed=inside,
   outside=~inside,unobserved_prior=eligible==0,sparse_prior=(eligible>0)&(eligible<5),repeated_prior=eligible>=5,
   distant_unobserved=distant&(eligible==0),distant_sparse=distant&(eligible>0)&(eligible<5),
   distant_repeated=distant&(eligible>=5))
 rows=[];pairs=[];exposure=[];readout=[]
 core=[('all','native'),('all','anchor'),('all','rotate'),('balance','all')]
 contrasts=core+[('all','response'),('response','anchor'),('anchor','native'),('ordinary','response'),
   ('omission','response'),('omission','chemistry'),('omission','placebo'),('omission','ordinary'),('context_paper','response')]
 for case,mask in scopes.items():
  # Keep support and display as post-hoc decomposition only.
  exposure.append(dict(scope=case,queries=int(mask.any(1).sum()),nominees=int(mask.sum()),measured=int((mask&(y!=0)).sum()),
      active=int((mask&(y>0)).sum()),weak=int((mask&(y<0)).sum()),mixed=int(((mask&(y>0)).any(1)&(mask&(y<0)).any(1)).sum())))
  for task in ('sign','report','joint'):
   if task!='sign'and case not in ('all','distant','near'):continue
   use=mask&(y!=0)if task=='sign'else mask
   valid=y!=0 if task=='report'else y>0
   target={'sign':'sign','report':'report','joint':'active'}[task]
   comparisons=contrasts if case in ('all','distant')and task=='sign'else core if case in ('all','distant','near')else [('all','native'),('all','anchor')]
   names={v for pair in comparisons for v in pair}
   scores={}
   for k in names:
    if k=='native':scores[k]=control[target][q][use]
    elif task!='joint':scores[k]=frames[k][task][q][use]
    else:scores[k]=rule.product(frames[k]['report'][q][use],frames[k]['sign'][q][use])
   tested=compare_predictions(scores,comparisons,valid[use],ii[use],t[use],a['groups'],task)
   for r in tested:r['subset']=case
   rows.extend(tested)
  if case in ('all','distant','near','displayed'):
   ix,j,k=np.where((mask&(y>0))[:,:,None]&(mask&(y<0))[:,None,:])
   qq=q[ix]
   units,groups,counts=np.unique(qq,return_inverse=True,return_counts=True);groups=groups.ravel()
   def vote(x):
    gap=x[ix,j]-x[ix,k]
    return np.bincount(groups,weights=(gap>0)+.5*(gap==0))/counts
   models={'native':vote(control['sign'][q])}
   for method in ROUTES:
    for task in ('sign','duel'):
     models[method+'__'+task]=vote(frames[method][task][q])
   for arm in ROUTES:
    for task in ('duel','sign'):
     name=arm+'__'+task
     for ref in ('native','anchor__'+task,arm+'__sign'):
      if name==ref:continue
      d,u,l=ci(models[name]-models[ref],a['groups'][units])
      pairs.append(dict(scope=case,model=name,control=ref,pairs=len(ix),mixed_queries=len(units),
        groups=np.unique(a['groups'][units]).size,auc=models[name].mean(),prior=models[ref].mean(),delta=d,low=u,high=l))
  log('evaluated',case,int(mask.sum()),reserve())
 # AUC for measurement on its own and conditional-active discrimination are
 # distinct. Compare four combinations on identical candidate addresses.
 for scope,use in [('all',keep),('distant',keep&distant),('near',keep&~distant)]:
  m=control['report'][q][use];s=control['sign'][q][use]
  z=frames['all'];a1=z['report'][q][use];b1=z['sign'][q][use]
  scores={'native':rule.product(m,s),'capture':rule.product(a1,s),'response':rule.product(m,b1),'combined':rule.product(a1,b1)}
  contrasts=[('capture','native'),('response','native'),('combined','native'),('combined','capture'),('combined','response')]
  tested=compare_predictions(scores,contrasts,y[use]>0,ii[use],t[use],a['groups'],'reported active')
  for u in tested:u['subset']=scope
  readout.extend(tested)
 tables=[table('intercept_science_'+name,data)for name,data in [('sign',rows),('pair',pairs),('supply',exposure),('factor',readout)]]
 done('intercept_science',tables,source=sha(Path(__file__)),replay=sha(HERE/'intercept_assess18.py'),
    roles=notes,native=OLD,labels=BENCH_HASH,peak=reserve(),
    scope='Held development predictions after repeated development selection. Registration includes measured weak. Unknown activity remains unknown.')
 for v in rows:
  if v['subset']=='distant'and v['scope']=='sign'and v['model']in ('all','omission'):
   log(v['model'],v['reference'],*[round(float(v[k]),6)for k in ('auc','control','delta','low','high')])
if __name__=='__main__':evaluate()
