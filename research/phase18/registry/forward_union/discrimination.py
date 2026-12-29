"""Conditional assay discrimination among issued, measured receptor candidates only."""
from analyze import *
ANALYSIS='86d107570c35b1cbd42425d96bdab3485ca20f8fd4da664d751f6009cea7ec6f'
def fitted_auc(a,h,valid,values,reference='conditional'):
 q,use= a.q,h.rows[a.q]&valid
 index,doc,ep=a.event.T
 eligible=use[index]
 cls=np.column_stack((doc[eligible],a.t[index[eligible]],ep[eligible]))
 _,key=np.unique(cls,axis=0,return_inverse=True);key=key.ravel()
 rr=np.argsort(key,kind='stable');split=np.split(index[eligible][rr],np.flatnonzero(np.diff(key[rr]))+1)
 keep=[x for x in split if a.y[x].min()<a.y[x].max()]
 c.insist(len(keep)>1)
 acts=np.array([a.component[q[x[0]]]for x in keep]);protein=np.array([a.t[x[0]]for x in keep])
 for k,x in enumerate(keep):c.insist((a.component[q[x]]==acts[k]).all()and(a.t[x]==protein[k]).all())
 groups=boot(acts,np.ones(len(keep),bool));recipients=boot(protein,np.ones(len(keep),bool),1717)
 aucs={k:np.array([auc(a.y[x],v[x])for x in keep])for k,v in values.items()}
 top=aucs[reference];scores={}
 for name,rank in aucs.items():
  gap=top-rank
  scores[name]=dict(auc=auc(a.y[use],values[name][use]),macro=float(rank.mean()),effect=delta(gap,groups),
      receptor=delta(gap,recipients),wins=int((gap>1.e-9).sum()),losses=int((gap< -1.e-9).sum()))
 return dict(pairs=int(use.sum()),active=int((use&(a.y==1)).sum()),groups=int(len(keep)),
     measured_members=int(len(np.unique(np.concatenate(keep)))),results=scores)
def main():
 z=c.item(c.pinned(OUT/'analysis.json',ANALYSIS));c.insist(z['source']==EVALUATION)
 c.pinned(CODE/'analyze.py',z['script'])
 b=signed();a=population(b,PANELS[1]);h=axis(a,a.mask[DEFAULT]);z0=z['panels'][a.name]['early']['sign']
 scores={}
 for name in ('fixed_raw','fixed_calibrated','fixed_replace_first','direct_raw','direct_calibrated'):
  order=orders(b,a,name)
  scores[name]=(order[a.q]==a.t[:,None])@(1./np.arange(1.,11.))
 matched=b.matrix[a.locations][a.q,:30]==a.t[:,None]
 hit=matched.any(1);rank=matched.argmax(1)
 for k in ('reported','share','conditional','positive'):scores[k]=b.estimated[k][a.locations][a.q,rank]
 models,meta=load()
 znull=np.zeros(len(a.q),'f')
 for j in range(0,a.n,768):
  rows=a.lookup[j:j+768];n=route.evidence.design(*packet(b.history,rows))
  control=np.zeros(n.ids.shape,'f')
  control[n.q,n.j]=models['control_sign'].predict(n.candidate,num_threads=1)
  good=(a.q>=j)&(a.q<j+len(rows))
  znull[good]=control[a.q[good]-j,rank[good]]
 scores['conditional_null']=znull
 checks=fitted_auc(a,h,hit,scores)
 for k in ('reported','share','conditional','positive','conditional_null'):
  for x in ('macro','auc'):c.insist(abs(checks['results'][k][x]-z0[k][x])<1.e-12)
 p=OUT/'matched.json';c.write(p,dict(checks=checks,code=c.sha(Path(__file__)),analysis=ANALYSIS))
 c.stamp(c.sha(p),checks['measured_members'])
 for k in ('direct_raw','reported','conditional_null','conditional','positive'):
  v=checks['results'][k]
  print(k,v['auc'],v['macro'],v['effect'],v['wins'],v['losses'])
if __name__=='__main__':main()

