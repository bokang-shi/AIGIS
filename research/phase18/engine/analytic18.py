"""Independent molecular response basis for a conditional protein operator.

The population models predict reporting and observed-active retrieval. The
response model is fitted on *measured pairs only* for each donor separately.
Molecules outside the frozen training bank never select centers, set scales,
or affect coefficient estimation. The model is evaluated in a separate pass.
"""
from panel18 import *
import gc,argparse
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits
from contextlib import nullcontext
PANELS={'common':('offaxis','offaxis_c34_clean','offaxis_natural'),'prot0':('prot0',),'family1':('family1',),'bdb':('offaxis_bdb',)}
FITNAMES=tuple(PANELS)
PROJ='72fb177ccad65a552bb91996e8cccab99d73dd69483cf1698e3894507ec6dbad'
RND=358723
BASIS=1792
def cohort(p):
 h=hashlib.sha256()
 for k in ('tr','lig','x','target','trdoc','label','px','end'):
  h.update(k.encode());h.update(p[k].tobytes())
 return h.hexdigest()
def molecular(p,query=False):
 f=D/'molecule.npy'
 assert sha(f)==PROJ
 if query and 'packed'in p:
  v=read(I/'evaluation'/(p['name']+'_features.npz'),'molecule','panel_sha256')
  assert str(v['panel_sha256'])==sha(I/'evaluation'/(p['name']+'.npz'))
  return v['molecule'][p['query_origin']].astype('f')
 return np.load(f,mmap_mode='r')[p['ix']if query else p['lig']].astype('f')
def activity(p):
 n=len(p['lig']);d,j=np.unique(p['target'],return_inverse=True);m=len(d)
 assert j.size==p['x'].size
 a,b,y,conflicts=unique_pairs(p['x'],j.ravel(),p['label'],m)
 assert np.array_equal(np.unique(y),np.array([0,1]))and len(np.unique(a*m+b))==len(a)
 positive=sparse.csr_matrix((np.ones(int(y.sum()),'f'),(a[y==1],b[y==1])),shape=(n,m))
 weak=sparse.csr_matrix((np.ones(int((1-y).sum()),'f'),(a[y==0],b[y==0])),shape=(n,m))
 assert positive.multiply(weak).nnz==0
 return d,positive,weak,conflicts
def scale(x,mu,sd):
 z=((x.astype('f')-mu)/sd).clip(-6,6)
 return np.column_stack([normal(z[:,:256]),normal(z[:,256:])])*.70710678
def centers(p,mol,d,pos,weak,k,seed):
 rng=np.random.default_rng(seed)
 count=(pos+weak).getnnz(0)
 # Square-root sampling covers smaller series as well as common ones.
 w=(pos+weak)@(1./np.sqrt(count.clip(1)));w/=w.sum()
 anchors=rng.choice(len(w),k,p=w,replace=False)
 mu=mol.mean(0,dtype='d').astype('f');sd=mol.std(0,dtype='d').clip(.002).astype('f')
 return dict(center=mu,scale=sd,anchor_pos=anchors,anchor=p['lig'][anchors],
             anchor_mol=scale(mol[anchors],mu,sd),donors=d,prior_count=count)
def bits(x):return np.unpackbits(x,axis=2,bitorder='little').transpose(1,0,2).copy(order='C').astype('f')
def landmarks(packed,mol,v,batch=1088):
 """Nonlinear RBF on five exact views and the two fixed molecular sketches."""
 ref=bits(v['anchor_fp']);rc=ref.sum(2)
 n=len(packed);k=v['anchor_mol'].shape[0]
 assert packed.shape==(len(mol),5,256)and mol.shape[1]==384
 for i in range(0,n,batch):
  u=bits(packed[i:i+batch]);qc=u.sum(2);avg=0.;peak=None
  for h in range(5):
   a=u[h]@ref[h].T
   sim=a/(qc[h,:,None]+rc[h,None,:]-a).clip(1.)
   avg=avg+.2*sim;peak=sim if peak is None else np.maximum(peak,sim)
  z=scale(mol[i:i+batch],v['center'],v['scale'])
  graph=z@v['anchor_mol'].T
  mix=.54*avg+.11*peak+.35*graph
  # Both centered smooth and near-match kernels. Keep continuous encoder
  # channels independently to expose direction even between distant pairs.
  phi=np.exp(4.*(mix-1.))+.08*mix
  assert phi.min()>=-.09 and phi.max()<=1.0801 and np.isfinite(phi).all()
  yield i,np.column_stack([phi,z]).astype('f')
def factors(packed,mol,v,train):
 n=len(packed);k=len(v['anchor'])+mol.shape[1]
 out=np.empty((n,k),'f')
 for i,z in landmarks(packed,mol,v):out[i:i+len(z)]=z
 if train:
  v['xmu']=out.mean(0,dtype='d').astype('f')
  sd=out.std(0,dtype='d').clip(.004).astype('f')
  # The two sets of columns have separate total scale budgets.
  v['xscale']=np.r_[np.repeat(.78/math.sqrt(k-384),k-384),np.repeat(.626/math.sqrt(384),384)].astype('f')/sd
 out-=v['xmu'];out*=v['xscale'];out.clip(-1.8,1.8,out=out)
 assert np.isfinite(out).all()
 return out
def solve(g,b,penalty):
 mat=np.array(g,dtype='d',order='F',copy=True)
 mat.flat[::len(mat)+1]+=penalty
 factor=cho_factor(mat,lower=True,overwrite_a=True,check_finite=False)
 return cho_solve(factor,np.asarray(b,'d'),check_finite=False).astype('f')
def conditioned(X,v,pos,weak,penalty):
 """Posterior mean response and ridge residuals over observed pairs."""
 a=pos.tocsc();b=weak.tocsc()
 n=len(v['donors']);width=X.shape[1];w=np.zeros((width,n),'f')
 npos=a.getnnz(0);nweak=b.getnnz(0);N=npos+nweak
 baseline=(npos.sum()+1)/(N.sum()+2)
 prior=(npos+5.*baseline)/(N+5.)
 for j in range(n):
  x=a.indices[a.indptr[j]:a.indptr[j+1]];y=b.indices[b.indptr[j]:b.indptr[j+1]]
  if not len(x)or not len(y):continue
  u=X[np.concatenate([x,y])]
  rhs=np.r_[np.ones(len(x),'f'),np.zeros(len(y),'f')]-prior[j]
  if len(u)<width:
   w[:,j]=u.T@solve(u@u.T,rhs,penalty)
  else:w[:,j]=solve(u.T@u,u.T@rhs,penalty)
 assert np.isfinite(w).all()
 return dict(response=w,positive=npos,weak=nweak,prior=prior.astype('f'),overall=np.float32(baseline))
def train(p,k=BASIS,seed=RND):
 d,pos,weak,conflicts=activity(p)
 assert not np.isin(d,p['hold']).any()
 fp=five(p)[0];mol=molecular(p)
 v=centers(p,mol,d,pos,weak,k,seed);v['anchor_fp']=fp[v['anchor_pos']]
 stamp('centers',k,len(d),len(fp),mol.shape)
 X=factors(fp,mol,v,True)
 stamp('basis',X.shape)
 Y=pos+weak
 # y_report and y_recorded_active are retrieval labels. Neither is the
 # conditional response head. Unknown status never enters that fit.
 gram=X.T@X
 c=np.column_stack([(Y.T@X).T,(pos.T@X).T])
 v['report'],v['retrieval']=np.split(solve(gram,c,8.),2,axis=1)
 stamp('exposure',pos.nnz,weak.nnz,conflicts)
 v.update(conditioned(X,v,pos,weak,1.1))
 v.update(seed=seed,cohort=cohort(p),axis=str(axis()['axis_sha256']),conflicts=conflicts,
          n_train=len(fp),gram_penalty=8.,response_penalty=1.1)
 assert np.array_equal(v['prior_count'],v['positive']+v['weak'])
 # Reference distribution on training molecules with no query-bank input.
 anchor=np.random.default_rng(seed+32).choice(len(fp),min(len(fp),6144),replace=False)
 for head in ('report','retrieval','response'):
  z=X[anchor]@v[head]
  v[head+'_mu']=z.mean(0);v[head+'_sd']=z.std(0).clip(.0001)
 stamp('measured fit',int(((v['positive']>0)&(v['weak']>0)).sum()),'mixed recipients')
 return v
def forecast(packed,mol,v):
 x=factors(packed,mol,v,False);pred={}
 for k in ('report','retrieval','response'):
  pred[k]=x@v[k]
  assert np.isfinite(pred[k]).all()
 return pred
def run(name,small=False):
 assert SCOPE=='publication'
 root=M/'analytic'/name;key='analytic_'+name
 if not small and (J/(key+'.json')).is_file():verified(key);return
 tic=time.time();panels=PANELS[name]
 p=panel(panels[0])
 if small:
  assert LOCAL
  sample=np.random.default_rng(5123).choice(len(p['lig']),8000,replace=False);sample.sort()
  ix=np.isin(p['x'],sample)
  for h in ('x','target','trdoc','label','px','end','tr','source'):p[h]=p[h][ix]
  p['x']=np.searchsorted(sample,p['x']).astype('i4');p['lig']=p['lig'][sample]
 full=dict(name=name,basis=BASIS,seed=RND,cohort=cohort(p),code=sha(Path(__file__)),guard=p['registration_guard'])
 dest=root/'weights.npz';card=dest.with_suffix('.json')
 if small:
  import tempfile
  temp=tempfile.TemporaryDirectory()
  dest=Path(temp.name)/'weights.npz';card=dest.with_suffix('.json')
 if not card.exists():
  model=train(p,k=120 if small else BASIS)
  save(dest,**model);write(card,dict(settings=full,weights=sha(dest)))
 else:
  meta=load(card);assert meta['settings']==full and meta['weights']==sha(dest)
  model=None
 v=read(dest);assert str(v['cohort'])==cohort(p)
 if model:
  for k,val in model.items():assert np.array_equal(v[k],val)
  del model
 gc.collect();files=[dest,card];rows=[]
 for pn in panels:
  q=panel(pn)
  if not small:assert cohort(q)==full['cohort']
  fp=five(q)[1];mol=molecular(q,True)
  n=min(len(fp),47)if small else len(fp)
  pr=forecast(fp[:n],mol[:n],v)
  one=forecast(fp[:1],mol[:1],v)
  for k in pr:np.testing.assert_allclose(one[k][0],pr[k][0],rtol=3.e-4,atol=3.e-5)
  stamp('queries',pn,n,round(time.time()-tic,2))
  if small:continue
  f=O/'analytic'/name/(pn+'.npz')
  save(f,**pr,donors=v['donors'],source=groupcheck(q),weights=sha(dest),axis=v['axis'],origin=q['query_origin'])
  files.append(f);rows.append(dict(panel=pn,n=n,source=groupcheck(q)))
 if small:
  temp.cleanup();return
 note=F/'analytic'/(name+'.json')
 write(note,dict(settings=full,queries=rows,measured_active=int(v['positive'].sum()),measured_weak=int(v['weak'].sum()),
       conflicts=int(v['conflicts']),donors=len(v['donors']),mixed=int(((v['weak']>0)&(v['positive']>0)).sum())))
 done(key,files+[note],settings=full,seconds=time.time()-tic)
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--fit',choices=FITNAMES);parser.add_argument('--smoke',action='store_true')
 args=parser.parse_args()
 with threadpool_limits(limits=TH,user_api='blas'):run(args.fit or FITNAMES[SLOT-1],args.smoke)
