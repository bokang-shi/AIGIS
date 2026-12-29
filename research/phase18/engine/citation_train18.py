"""Calibrate historical chemical prototype nominations without contemporaneous labels.

All comparisons here use the same 154-way proposal pool. Tests using exactly
one nomination source across all previously unreported proteins are separate.
"""
import citation_offer18 as c
from paths18 import *
import argparse, gc
from scipy.special import expit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import lightgbm as lgb
CUTS={'before':(c.DAYS[2:-1],[c.DAYS[-1]]),'after':(c.DAYS[2:],list(c.LATE))}
SCHEMES=['structure','topics','placebo','integrated','balanced']
TASKS=['activity','observation','sign','choice']
def specs():
 return {k:sha(c.HERE/k)for k in ['citation_train18.py','citation_offer18.py','citation_prior18.py','time_model18.py']}
def available(k,all_rank=False):
 f=c.path(k);r=verified('cite_lattice_'+k,False)
 assert r['files'][str(f.relative_to(R))]==sha(f)
 assert r['source']==sha(c.HERE/'citation_offer18.py')and r['panel']==k
 keys=() if all_rank else ('ids','origin','features','cols')
 d=read(f,*keys)
 a=d['ids'];assert a.shape==(len(d['origin']),c.UNION)
 assert a.min()>=0 and np.all(np.diff(np.sort(a,1),axis=1)>0)
 assert d['features'].shape==(*a.shape,len(d['cols']))
 risk=c.foundation((c.LAST if k in c.LATE else k)+'/early','risk')['risk']
 assert risk[a].all()
 return d
def columns(cols,view):
 fb=tuple(str(k) for k in cols)
 if view=='structure':h=('structured_','offset_structured','prior_structured')
 elif view=='topics':h=('language_','citation_','prior_topics','prior_structured','offset_language','offset_citation')
 elif view=='placebo':h=('deranged_','prior_structured','prior_permuted')
 else:
  assert view in ('integrated','balanced')
  h=tuple(k for k in fb if not k.startswith(('deranged_','prior_permuted')))
 chosen=[k for k in fb if k.startswith(h)]
 assert len(chosen)>=5 and len(chosen)==len(set(chosen))
 return [fb.index(k) for k in chosen],chosen
def study_groups(n,papers):
 a,b=papers.T;b=n+np.unique(b,return_inverse=True)[1].ravel()
 assert a.min()>=0 and a.max()<n
 v=int(b.max())+1
 m=csr_matrix((np.ones(len(a),'i4'),(a,b)),shape=(v,v))
 return connected_components(m,directed=False)[1][:n]
def aligned(k,d,view):
 z=c.foundation(k+'/episodes','queries','pair','receptor','sign','novel','papers','first')
 assert np.array_equal(d['origin'],z['queries'])
 ix=np.flatnonzero(z['novel'])
 idx=np.full(len(z['queries']),-1,'i4');idx[ix]=np.arange(len(ix))
 t=z['receptor'];q=idx[z['pair']];r=c.foundation(k+'/early','risk')['risk']
 assert np.all(q[r[t]]>=0)and np.array_equal(np.unique(z['pair'][r[t]]),ix)
 y=np.full((len(ix),c.UNION),-2,'i1')
 ii=np.flatnonzero(r[t])
 keys,j=np.where(d['ids'][ix][q[ii]]==t[ii,None]);i=ii[keys]
 y[q[i],j]=z['sign'][i];assert np.count_nonzero(y!=-2)==len(i)
 part=study_groups(len(idx),z['papers'])[ix]
 w=(1./np.sqrt(np.bincount(part)[part])) if view=='balanced' else np.ones(len(part))
 w=(w/w.mean()).astype('f')
 use,names=columns(d['cols'],view)
 x=d['features'][ix][:,:,use].astype('f')
 assert np.isfinite(x).all()and np.isin(y,[-2,-1,0,1]).all()
 return x,y,w,names,dict(n=len(ix),articles=len(set(part)),observations=len(i),active=int((y==1).sum()),
  weak=int((y==0).sum()),positive_proteins=len(np.unique(t[i][z['sign'][i]==1])),latest=int(z['first'].max()))
def fit(x,y,w,cols,task,probe=False):
 g=y.shape[1];grp=None
 if task=='sign':
  i,j=np.where(y>=0);t=(y[i,j]==1);weights=w[i]
  use=x[i,j]
 elif task=='choice':
  ok=(y==1).any(1)
  t=(y[ok].ravel()==1)
  grp=np.full(ok.sum(),g,'i4')
  weights=np.repeat(w[ok],g);use=x[ok].reshape(-1,len(cols))
 else:
  t=(y.ravel()==1)if task=='activity'else(y.ravel()!=-2)
  weights=np.repeat(w,g);use=x.reshape(-1,len(cols))
 assert len(cols)==use.shape[1]and len(t)==len(weights)==len(use)and 0<t.sum()<len(t)
 # The sparsest supervised sign head is deliberately smaller. Every
 # unobserved target is excluded from this fit, including ambiguous signs.
 seed=1799442+31*TASKS.index(task)
 options=dict(objective='binary',feature_fraction=.80,lambda_l2=2.8,
  num_leaves=7 if task=='sign'else 12,min_data_in_leaf=28 if task=='sign'else 70,
  max_bin=63,min_sum_hessian_in_leaf=.18,learning_rate=.04,seed=seed,
  force_col_wise=True,verbosity=-1,num_threads=TH,deterministic=True,metric='None')
 if grp is not None:options.update(objective='lambdarank',lambdarank_truncation_level=10,lambdarank_norm=True)
 model=lgb.train(options,lgb.Dataset(use,label=t.astype('i4'),weight=weights,group=grp,feature_name=cols),
    num_boost_round=5 if probe else (82 if task=='sign'else 154))
 score=model.predict(use[:103],num_threads=TH,raw_score=True)
 copy=lgb.Booster(model_str=model.model_to_string())
 np.testing.assert_allclose(copy.predict(use[:103],num_threads=TH,raw_score=True),score,rtol=1e-8,atol=1e-8)
 return copy,dict(options=options,rows=len(t),positives=int(t.sum()),rounds=model.num_trees())
def evaluate(models,d,view,block=768):
 use,cols=columns(d['cols'],view)
 z=d['features'];n=len(z);width=z.shape[1]
 out=np.empty((n,width,len(TASKS)),dtype='f')
 for start in range(0,n,block):
  sl=slice(start,start+block)
  x=np.ascontiguousarray(z[sl][:,:,use].reshape(-1,len(use)),dtype='f')
  for j,key in enumerate(TASKS):
   assert models[key].feature_name()==cols
   out[sl,:,j]=models[key].predict(x,num_threads=TH,raw_score=True).reshape(-1,width)
 assert np.isfinite(out).all()
 return out
def combine(raw):
 a,b,s,r=[raw[:,:,j]for j in range(len(TASKS))]
 # Conditional positive given measured multiplied by examination.
 # Ranking uses logits as uncalibrated utilities, not probabilities.
 fact=b-np.logaddexp(0.,-s)
 return {'active':a,'reported':b,'sign':s,'pairwise':r,'factor':fact,'combined':.38*a+.32*fact+.30*r}
def prediction(k,view):return O/'citations/learned'/view/(k+'.npz')
def train(cut,view,probe=False):
 tag='cite_learn_'+cut+'_'+view
 if (J/(tag+'.json')).exists()and not probe:verified(tag);return
 past,nxt=CUTS[cut];t=time.time()
 studies={};xs=[];ys=[];weights=[];cols=None
 for k in past:
  d=available(k);x,y,w,names,studies[k]=aligned(k,d,view);del d
  if cols is not None:assert cols==names
  cols=names
  assert studies[k]['latest']<=(2021 if cut=='before'else 2023)
  stamp(k,studies[k]);xs.append(x);ys.append(y);weights.append(w)
 x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(weights)
 del xs,ys,weights;gc.collect();files=[];metadata={};m={}
 for task in TASKS:
  model,meta=fit(x,y,w,cols,task,probe);m[task]=model;metadata[task]=meta
  if not probe:
   f=M/'citations/learned'/cut/view/(task+'.txt');text(f,model.model_to_string());files.append(f)
  stamp('fit',view,task,meta['positives'],round(time.time()-t,2))
 del x,y,w;gc.collect()
 for k in nxt:
  d=available(k);scores=evaluate(m,d,view)
  idx=np.array([2,0,3,1,0])
  tiny={s:(v if s=='cols'else v[idx])for s,v in d.items()}
  assert np.array_equal(evaluate(m,tiny,view,block=1),scores[idx])
  if not probe:
   f=prediction(k,view);save(f,origin=d['origin'],ids=d['ids'],scores=scores,tasks=np.asarray(TASKS))
   files.append(f)
  del d,scores;gc.collect();stamp('sealed',k,round(time.time()-t,2))
 if not probe:done(tag,files,forecast={a:sha(J/('cite_lattice_'+a+'.json'))for a in past+nxt},program=specs(),train=studies,
   version=lgb.__version__,scheme=view,cut=cut,columns=cols,details=metadata,elapsed=time.time()-t)
if __name__=='__main__':
 assert SCOPE=='publication'
 args=argparse.ArgumentParser();args.add_argument('--probe',action='store_true');args=args.parse_args()
 k,view=[(p,q)for p in CUTS for q in SCHEMES][SLOT-1]
 with c.threadpool_limits(TH):train(k,view,args.probe)
