"""Lightweight, pure NumPy replays without loading the fitting toolchain."""
from paths18 import *
LATE={'offaxis':'f328432fb4a40a3f03143794fe40cc687d977d94526ee37db4f97bacfe51a232',
      'supported_late':'4e92b86890e8135c536a9825b56b70347109680e5c1ed06d2693f9f527f077fc'}
def population(name):
 assert name in LATE
 f=I/'evaluation'/(name+'.npz')
 assert sha(f)==LATE[name]
 z=read(f,'q','t','y','query_group','scaffold_group','acc','doc_id','report_pair','report_doc')
 assert np.array_equal(read(A/'axis.npz','acc')['acc'][z['t']],z['acc'])
 masks={'date':np.ones(len(z['q']),dtype=bool)}
 if name=='offaxis':
  k=read(I/'evaluation/offaxis_identity.npz')
  assert str(k['panel_sha256'])==LATE[name]
  masks['identity']=k['identity_pair_keep']
  masks['hard']=k['novel_pair_keep']&read(I/'evaluation/novelty18.npz','no_earlier_target_or_chemical')['no_earlier_target_or_chemical']
 return z,masks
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
def panel(name):
 truth,filters=population(name)
 f=O/'role/cohort_93451'/(name+'.npz')
 rec=verified('role_rank_cohort_93451',False);assert rec['files'][str(f.relative_to(R))]==sha(f)
 pos=read(f,'origin')['origin']
 keep=filters.get('identity',filters['date'])&np.isin(truth['q'],pos)
 if name=='supported_late':assert (len(pos),len(np.unique(truth['q'][keep])),truth['y'][keep].sum())==(45100,45100,43699)
 else:assert len(np.unique(truth['q'][keep]))==2651
 return truth,keep,pos
def controls(name):
 chem=read(O/'staged'/(name+'.npz'),'chemical_combined','chemical_sharp','query_origin')
 assert np.array_equal(chem['query_origin'],np.arange(len(chem['query_origin'])))
 return chem
