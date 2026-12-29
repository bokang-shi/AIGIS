"""Deterministic 2024 calibration fits. No evaluation labels imported."""
from source_tables import *
import gc,platform
sys.path.append(str(A.parent/'phase11/2026-12-12/lib'))
import lightgbm as lgb
SEED=241225
MATCH=('reported','positive','conditional','control_sign','share','share_flat','rank_only','control_share')
QUERY=('priority','direct','route','route_reduced','route_flat','route_without','route_shuffle')
def base():
 c.insist(lgb.__version__=='4.6.0')
 return dict(data=metadata(),script=c.sha(Path(__file__)),protocol=c.sha(CODE/'FIT.md'),learner=lgb.__version__,numpy=np.__version__,
   seed=SEED,objective='fractional cross entropy with exact sample weights')
def seal_text(p,v):
 c.room()
 if p.exists():c.insist(p.read_bytes()==v,'model replay '+p.name);return
 with p.open('xb')as f:f.write(v)
def train(label,X,y,w,features):
 leaf,rounds,depth,samples=(13,146,4,240)if len(X)>30000 else(7,110,3,96)
 if label.startswith('route'):leaf,rounds,depth,samples=7,70,3,128
 pars=dict(objective='cross_entropy',metric='None',num_threads=2,deterministic=True,force_col_wise=True,
  num_leaves=leaf,max_depth=depth,max_bin=63,min_data_in_leaf=samples,min_sum_hessian_in_leaf=2.,
  seed=SEED,learning_rate=.056,lambda_l2=5.,verbosity=-1)
 c.insist(np.isfinite(X).all()and np.isfinite(w).all()and np.all((y>=0)&(y<=1))and (w>0).all())
 weights=(w/np.mean(w)).astype('f')
 fit=lgb.Dataset(X,label=y.astype('f'),weight=weights,feature_name=features)
 model=lgb.train(pars,fit,num_boost_round=rounds)
 info=dict(parameters=pars,rounds=rounds,used=model.num_trees(),features=features,n=int(len(X)),
  weighted_mean=float(np.average(y,weights=weights)),values=c.digest(X),objective=c.digest(y.astype('f')),weights=c.digest(weights))
 snap=model.model_to_string().encode('utf8')
 path=OUT/(label+'.txt');seal_text(path,snap)
 h=lgb.Booster(model_file=str(path))
 rows=np.r_[np.arange(64),np.arange(len(X)-64,len(X))]
 pred=model.predict(X[rows],num_threads=1);copy=h.predict(X[rows],num_threads=1)
 c.same(pred,copy);c.insist(np.isfinite(copy).all()and ((copy>=0)&(copy<=1)).all())
 info.update(sha256=c.sha(path),bytes=path.stat().st_size,control=c.digest(pred))
 c.write(OUT/(label+'.json'),info)
 c.stamp(label,len(X),info['used'],info['bytes'])
 return c.sha(OUT/(label+'.json'))
def shuffle(y,blocks,rng):
 z=y.copy();seq=np.argsort(blocks,kind='stable')
 for idx in np.split(seq,np.flatnonzero(np.diff(blocks[seq]))+1):z[idx]=rng.permutation(y[idx])
 return z
def main():
 ref=base()
 v=tables();u,d=earlier()
 a=alignment(v,d);r=np.random.default_rng(SEED)
 info={}
 doc=np.power(a.weights.astype('f8'),-.5)
 rec=doc[a.q]
 obs=a.obs
 y=a.active.astype('f')
 frac=y/d.n[a.q].clip(min=1)
 ranks=a.data[:,0]
 control_share=shuffle(frac,ranks,r);control_sign=shuffle(y[obs],d.doc[a.q[obs]],r)
 c.insist(not np.array_equal(control_share,frac)and not np.array_equal(control_sign,y[obs]))
 check=dict(union=int(len(obs)),reported=int(obs.sum()),active=int(y.sum()),sign_changes=int((control_sign!=y[obs]).sum()),
     utility_changes=int((control_share!=frac).sum()))
 c.insist(list(check.values())[:3]==[382907,19161,16422])
 for label in MATCH:
  X=a.data;names=a.candidate_keys;w=rec
  target=frac
  if label=='reported':target=obs
  elif label=='positive':target=y
  elif label in ('conditional','control_sign'):
   X=X[obs];target=control_sign if label=='control_sign'else y[obs];w=w[obs]
  elif label=='share_flat':w=np.ones_like(rec)
  elif label=='rank_only':
   keep=[0,1,2,3,4,5,6,7,8,9,10]
   X=np.ascontiguousarray(a.data[:,keep]);names=[names[j]for j in keep]
  elif label=='control_share':target=control_share
  info[label]=train(label,X,target,w,names)
  del X;gc.collect()
 del rec
 positive=d.n>0;novel=u.n>0
 qs=a.query[positive];qh=byquery(v,u)[novel]
 c.insist(qs.shape[1]==qh.shape[1]and qs.shape[1]==len(a.query_keys))
 combined=np.vstack((qs,qh))
 truth=np.r_[np.ones(len(qs)),np.zeros(len(qh))]
 keys,width=np.unique(u.doc,return_counts=True)
 largest=keys[np.argmax(width)];sub=np.r_[np.full(len(qs),True),u.doc[novel]!=largest]
 c.insist(int((~sub).sum())>0)
 _,ix,size=np.unique(u.doc,return_inverse=True,return_counts=True)
 levels=np.r_[doc[positive],size[ix.ravel()[novel]]**-.5]
 check.update(direct=int(len(qs)),unfamiliar=int(len(qh)),omit=int((~sub).sum()))
 for key in QUERY:
  names=a.query_keys;X=qs;w=doc[positive]
  if key=='priority':target=a.lead[positive]
  elif key=='direct':target=a.gain[positive]
  else:
   target=truth.copy();X=combined;w=levels.copy()
   if key=='route_flat':w.fill(1.)
   if key=='route_reduced':
    X=np.ascontiguousarray(X[:,:a.direct_features]);names=names[:a.direct_features]
   if key=='route_without':X=X[sub];target=target[sub];w=w[sub]
   if key=='route_shuffle':
    # Preserve the joint distribution of label and study weight.
    perm=r.permutation(len(w));target=target[perm];w=w[perm]
   for value in (0,1):w[target==value]/=w[target==value].sum()
   c.insist(abs(w[target==0].sum()-w[target==1].sum())<1.e-8)
  info[key]=train(key,X,target,w,names)
  gc.collect()
 p=OUT/'models.json'
 c.write(p,dict(settings=ref,fits=info,checks=check,query=a.query_keys,candidate=a.candidate_keys))
 c.stamp(c.sha(p),check)
if __name__=='__main__':main()

