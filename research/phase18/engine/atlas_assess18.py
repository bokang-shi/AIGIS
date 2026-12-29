"""Evaluation only. Eligible historical US patent development studies."""
from atlas_apply18 import *
def population(n):
 assert n in PINS
 f=I/'evaluation'/(n+'.npz');assert sha(f)==PANELS_LATE[n][0]
 data=read(f,'q','t','y','acc','scaffold_group','query_group','report_pair','report_doc','doc_id')
 assert np.array_equal(axis()['acc'][data['t']],data['acc'])
 keep=np.ones(len(data['q']),dtype=bool)
 masks={'date':keep}
 if n=='offaxis':
  h=read(I/'evaluation/offaxis_identity.npz')
  assert str(h['panel_sha256'])==sha(f)
  masks['identity']=h['identity_pair_keep']
  masks['hard']=h['novel_pair_keep']&read(I/'evaluation/novelty18.npz','no_earlier_target_or_chemical')['no_earlier_target_or_chemical']
 return data,masks
def performance(r,keep,top):
 assert top.ndim==2 and top.shape[1]==10 and (top>=0).all() and (top<20429).all()
 assert (np.diff(np.sort(top,axis=1),axis=1)>0).all()
 q,t,y=[r[k][keep]for k in ('q','t','y')]
 nq=len(top);seen=top[q,:]==t[:,None]
 tp=np.zeros_like(top,dtype='f');fp=tp.copy()
 for direction,z in [(1,tp),(0,fp)]:
  i,c=np.where(seen&(y==direction)[:,None]);z[q[i],c]=1.
  assert z.sum()==len(i)
 n=np.bincount(q[y==1],minlength=nq)
 valid=n>0
 ap=(tp*tp.cumsum(1)/np.arange(1,11)).sum(1)/n.clip(1)
 hit=seen.any(1)
 out=dict(queries=len(np.unique(q)),positive=int(valid.sum()),actives=int(y.sum()),weak=int((y==0).sum()),
   map10=ap[valid].mean(),hit1=tp[valid,0].mean(),hit10=(tp[valid].sum(1)>0).mean(),
   recall10=(tp[valid].sum(1)/n[valid]).mean(),active_hits=int(tp.sum()),weak_hits=int(fp.sum()),
   weak_fraction=fp.sum()/max(1,(y==0).sum()),active_proteins=len(np.unique(t[hit&(y==1)])))
 return out,ap,valid
def paired(r,ap,ref,valid,rows=1600):
 _,gi=np.unique(r['query_group'][valid],return_inverse=True)
 gi=gi.ravel();size=np.bincount(gi);groups=len(size)
 weight=np.bincount(gi,weights=(ap-ref)[valid]);tot=weight.sum()
 rng=np.random.default_rng(543101);boot=[]
 for i in range(0,rows,50):
  ex=rng.integers(groups,size=(50,groups))
  boot.extend(weight[ex].sum(1)/size[ex].sum(1))
 lo,hi=np.quantile(boot,[.025,.975])
 return dict(delta=tot/size.sum(),blocks=groups,lower=lo,upper=hi,
        leave1low=np.min((tot-weight)/(size.sum()-size).clip(1)))
def run(n):
 tag='atlas_metrics_'+n
 if (J/(tag+'.json')).is_file():verified(tag);return
 r,m=population(n)
 verified('atlas_decision_'+n)
 pred=read(O/'atlas/policy'/(n+'.npz'))
 chem,w,_,s,h=baseline(n)
 methods={'breadth':w,'chemical_combined':chem}
 methods.update({k:v for k,v in pred.items()if v.shape==w.shape})
 # Chemical-only is a restricted supported pool. The contact scores have their own restricted pool.
 for k in ('corrected','decoy','radius','template'):
  methods['restricted_'+k]=read(PRIVATE/'publication/results/atlas'/n/('strict_'+k+'.npz'),'top')['top'][:,:10]
 rows=[]
 if n=='supported_late':m['no_alias']=pred['aliases'][r['q']]==0
 for label,keep in m.items():
  _,ref,v=performance(r,keep,w)
  for key,x in methods.items():
   profile,ap,valid=performance(r,keep,x)
   domain='supported only' if key=='chemical_combined'else ('1412 verified receptors'if key.startswith('restricted_')else'open competition')
   row=dict(panel=n,slice=label,method=key,scope=domain,**profile)
   if not key.startswith('restricted_')and key not in ('breadth','chemical_combined')and not key.endswith('_prior')and not key.startswith('shuffle_'):
    row.update(paired(r,ap,ref,valid))
   rows.append(row)
   if label in ['identity','no_alias','hard'] and key in ['breadth','distinct','availability','conservative','shuffle_distinct','chemical_combined']:
    stamp(label,key,round(profile['map10'],6),profile['active_hits'],profile['weak_hits'],tuple(round(row[g],5)for g in ['lower','upper']if g in row))
 f=F/'atlas'/(n+'.tsv');table(f,rows);done(tag,[f],code=sha(Path(__file__)),n=len(rows),unit='query_group',note='Exploratory paired development intervals, count positive queries. Subset refers to retained labels.')
if __name__=='__main__':
 for n in PINS:run(n)

