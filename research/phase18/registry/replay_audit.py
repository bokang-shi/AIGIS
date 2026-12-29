"""Paired receptor × scaffold accounting for the two discovery partitions.

Reuses the Phase XVII contribution convention from interval17.py. This analysis
reads committed predictions and development labels. It never ranks a protein.
"""
from core import *
F=Z/'full';O=F/'phase17'
S=W.parent.parent/'phase17_2026-12-20/protein';E=W.parent/'engine'
sys.path.insert(0,str(E))
import panel18
SC=A/'phase16_2026-12-20/response/matched/blocks.npz'
def bypair(top,q,t,n=20429):
 k=q.astype('i8')*n+t
 assert np.all(np.diff(k)>0)
 c=np.bincount(q);w=1./c[q]
 z=np.arange(len(top))[:,None]*n+top
 loc=np.searchsorted(k,z)
 m=k[loc.clip(max=len(k)-1)]==z;idx=loc[m]
 p=np.zeros((len(k),3),'d')
 p[idx,0]=(m.cumsum(1)/np.arange(1,11))[m]*c[q[idx]]/np.minimum(10,c[q[idx]])
 p[idx,1]=1
 p[loc[m[:,0],0],2]=c[m[:,0]]
 return p,w
def bootstrap(y,t,sc,w,seed=7018,reps=2400):
 # Make a draw for each receptor and each chemical scaffold, multiply their
 # weights, and keep identical draws for all methods and all target metrics.
 a,b=[np.unique(k,return_inverse=True)[1].reshape(-1)for k in (t,sc)]
 r=np.random.default_rng(seed);means=[]
 for i in range(0,reps,30):
  z=r.exponential(size=(30,a.max()+1))[:,a]
  z*=r.exponential(size=(30,b.max()+1))[:,b]
  z*=w
  means.append((z@y)/z.sum(1,keepdims=True))
 return np.quantile(np.vstack(means),[.025,.975],axis=0)
def comparison(y,q,t,node,name,methods,contrasts):
 old={};res=[]
 for key in methods:old[key],w=bypair(y[key],q,t)
 v=read(SC,'keys','sc')
 chem=read(R17/'study.npz','ids')['ids'][y['study_i'][q]]
 sc=v['sc'][chem].astype('i8');sc=np.where(sc<0,-2-v['keys'][0,chem].astype('i8'),sc)
 data=np.column_stack([old[k]-old[c]for k,c in contrasts])
 point=np.average(data,weights=w,axis=0)
 bounds=bootstrap(data,t,sc,w)
 for j,(k,c) in enumerate(contrasts):
  for g,metric in enumerate(('map10','recall10','hit1')):
   v=3*j+g
   delta=np.bincount(t,weights=w*data[:,v])
   dominant=np.argmax(abs(delta))
   # Contribution after omitting the absolute largest receptor, renormalised.
   keep=t!=dominant
   res.append(dict(fold=name,arm=k,control=c,metric=metric,change=float(point[v]),low=float(bounds[0,v]),high=float(bounds[1,v]),queries=int(q.max()+1),positive_proteins=len(np.unique(t)),positive_pairs=len(q),scaffolds=len(np.unique(sc)),replicates=2400,excluding_largest_receptor=float(np.average(data[keep,v],weights=w[keep]))))
 return res
def flow(y,q,t,name,n=20429):
 # Unrecoverable losses from a fixed top-ten-within-source candidate list.
 # Group truth is used only to explain error after irreversible prediction.
 src=y['group'][t];order=y['best_within'][q].reshape(-1,3,10)[np.arange(len(q)),src,:]
 loc=(order==t[:,None]);rank=np.where(loc.any(1),loc.argmax(1)+1,11)
 before=y['legacy10'][q]==t[:,None]
 after=y['top10'][q]==t[:,None]
 quota=(y['source_slots'][q]//10==src[:,None]).sum(1)
 assert np.array_equal(rank<=quota,after.any(1))
 b=before.any(1);c=after.any(1)
 out=[]
 for k,h in [('all',src>=0),('linked',src==1),('unlinked',src==0)]:
  if not h.any():continue
  out.append(dict(fold=name,stratum=k,queries=len(np.unique(q[h])),positive_pairs=int(h.sum()),proteins=len(np.unique(t[h])),old_hits=int(b[h].sum()),new_hits=int(c[h].sum()),
    shared=int((b&c&h).sum()),lost=int((b&~c&h).sum()),gained=int((~b&c&h).sum()),rank_over_ten=int((h&(rank>10)).sum()),
    candidate_no_slot=int((h&(rank<=10)&(quota==0)).sum()),candidate_too_few_slots=int((h&(rank<=10)&(quota>0)&(rank>quota)).sum()),
    recall_ceiling_any_source10=float((rank[h]<=10).mean()),mean_allocated_slots=float(quota[h].mean())))
  r=out[-1];assert sum(r[j]for j in ('new_hits','rank_over_ten','candidate_no_slot','candidate_too_few_slots'))==r['positive_pairs']
 return out

def concentration(y,a,name):
 out=[]
 for k in ('legacy10','top10','held10','ext10'):
  v=y[k];idx=np.unique(v)
  count=np.bincount(v.ravel(),minlength=len(a['acc']));pos=np.bincount(v[:,0],minlength=len(a['acc']))
  out.append(dict(fold=name,rule=k,candidates_observed=len(idx),distinct_first=int(np.count_nonzero(pos)),
    max_query_fraction=float(count.max()/len(v)),top10_slot_fraction=float(np.sort(count)[-10:].sum()/v.size),
    effective_count=float(v.size**2/np.dot(count.astype('d'),count)),top10_first_fraction=float(np.sort(pos)[-10:].sum()/len(v)),
    offaxis_fraction=float((a['t'][v]<0).mean())))
 return out

def main():
 tables={k:[]for k in ('uncertainty','errors','concentration')};inp=[]
 for name in ['prot0','family1']:
  z=O/(name+'.npz');p=panel18.panel(name);a=panel18.axis();y=read(z)
  assert sha(z)==json.loads(z.with_suffix('.json').read_bytes())['outputs'][label(z)]['sha256']
  assert str(y['axis_sha256'])==str(a['axis_sha256'])
  assert str(y['panel_sha256'])==panel18.groupcheck(p)
  keep=p['y']==1;t=p['t'][keep]
  qix,q=np.unique(p['q'][keep],return_inverse=True);q=q.ravel()
  assert np.array_equal(qix,y['qix']) and np.array_equal(p['ix'][qix],y['study_i'])
  contrasts=[('top10','legacy10'),('top10','old_slots10'),('top10','old_winners10'),('old_slots10','legacy10'),('old_winners10','legacy10'),('top10','linked10'),('recount10','top10'),('top10','local10')]
  methods=sorted(set(k for pair in contrasts for k in pair))
  tables['uncertainty'].extend(comparison(y,q,t,0,name,methods,contrasts))
  tables['errors'].extend(flow(y,q,t,name))
  tables['concentration'].extend(concentration(y,a,name))
  inp.extend([z,z.with_suffix('.json'),R17/(name+'.npz')])
  print(tables['errors'][-1],flush=True)
 outputs=[]
 for k,rows in tables.items():
  dest=O/(k+'.tsv');table(dest,rows);outputs.append(dest)
 final('full/phase17/diagnostics',[W/'replay_audit.py',E/'panel18.py',S/'interval17.py',S/'quantify17.py'],[*inp,SC,R17/'study.npz',F/'axis.npz'],outputs,
       method='Fixed top-ten lists from the discovery panels. Count only known positives. Unmeasured competitors retain their position. Receptor times scaffold multiplier intervals are descriptive. No selection or multiplicity correction.')
if __name__=='__main__':main()

