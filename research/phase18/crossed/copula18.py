"""Episode-fitted two-class copula and residual conditional log-likelihoods.

No training record for either held cluster. All feature maps depend on
one object at a time or on a reference empirical distribution. Cross-tail
evidence is the bivariate-block log ratio less both marginal log ratios.
"""
from split18 import *
import scipy.linalg as la
from scipy.special import ndtri,expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

SEED=970791
def projections(z):
 rng=np.random.default_rng(SEED)
 # Fixed sketch, independent of all responses, input order and cohort.
 def sk(x,n):
  x=x.reshape(len(x),-1).astype(np.float32)
  rp=rng.standard_normal((x.shape[1],n),dtype='f')/np.sqrt(float(x.shape[1]))
  return x@rp.astype('f')
 def choose(x,n):
  return np.ascontiguousarray(x[:,rng.choice(x.shape[1],n,replace=False)],dtype='f')
 g=np.nan_to_num(z['properties'],nan=0.,posinf=0.,neginf=0.)
 g=np.c_[g,np.unpackbits(z['bits'],axis=2).sum(2)].astype('f')
 drug=[g,sk(np.unpackbits(z['bits'],axis=2),128),sk(z['graph'],128)]
 rec=[choose(z['esm'][:,0],192),choose(z['esm'][:,1],128),sk(z['ph'],128)]
 # An ESM subspace is sampled rather than projecting across its outlier channels.
 v=[('shape',drug[0],rec[0]),('code',drug[1],rec[1]),('graph',drug[2],rec[2])]
 for j in range(3):
  v.append((f'mosaic{j}',np.column_stack([choose(x,42)for x in drug]),np.column_stack([choose(x,42)for x in rec])))
 for _,a,b in v:assert np.isfinite(a).all() and np.isfinite(b).all()
 return v
def distribution(x,idx,n):
 # Equal weight for distinct training entities in each empirical CDF.
 a=np.unique(idx[:n]);allx,reverse=np.unique(idx,return_inverse=True)
 r=np.empty((len(allx),x.shape[1]),'f')
 for k in range(x.shape[1]):
  h=np.sort(x[a,k]);w=x[allx,k]
  p=(np.searchsorted(h,w,'left')+np.searchsorted(h,w,'right')+1)*(.5/(len(h)+1))
  r[:,k]=ndtri(p).clip(-3,3)
 return r[reverse.ravel()]
def balance(ids):
 u,i,c=np.unique(ids,return_inverse=True,return_counts=True)
 return c[i.ravel()].astype('f')**(-.5)
def gram(x,u):
 m=(x[:len(u)].T@u)
 b=(x[:len(u)]-m)*np.sqrt(u[:,None])
 return m,b.T@b
def likelihood(x,y,w,cut):
 y0=w*(1-y);y1=w*y;n=len(y)
 (m0,g0),(m1,g1)=[gram(x,p/p.sum()) for p in (y0,y1)]
 s=(g0+g1)*.5
 u=x-(m1+m0)*.5
 c=m1-m0
 def normalize(a):
  return (a-a[:n].mean())/max(a[:n].std(),.0001)
 def inv(mat,t):
  g=mat.copy()
  g.flat[::len(mat)+1]+=t
  return la.cho_solve(la.cho_factor(g,lower=True,overwrite_a=True,check_finite=False),np.eye(len(g),dtype='f'),check_finite=False)
 def energy(lo,hi,t):
  sl=slice(lo,hi);X=u[:,sl];a=c[sl]
  h0=inv(g0[sl,sl],t);h1=inv(g1[sl,sl],t)
  h=inv(s[sl,sl],t)
  loc=X@(h@a)
  # Difference of two class energies. The discarded determinants and
  # terms independent of the query are removed by training centring.
  curv=np.sum((X@(h0-h1))*X,axis=1)*.5
  score=curv+X@(((h0+h1)*.5)@a)
  return np.stack([loc,curv,score],1)
 features={}
 for level,tau in [('deep',.45),('flat',6.)]:
  d=energy(0,cut,tau);t=energy(cut,x.shape[1],tau);p=energy(0,x.shape[1],tau)
  for typ,a in [('drug',d),('target',t),('joint',p),('interaction',p-d-t)]:
   for key,b in zip(('location','scale','both'),a.T):
    features[level+'_'+typ+'_'+key]=normalize(b)
 return features
def transform(z,views,r,q):
 h=np.r_[r,q];n=len(r)
 y=z['y'][r].astype('f')
 w=np.sqrt(balance(z['dc'][r])*balance(z['tc'][r]))
 w2=balance(z['drug'][r])*balance(z['t'][r])
 row={}
 for name,d,t in views:
  a=distribution(d,z['drug'][h],n);b=distribution(t,z['t'][h],n)
  f=np.ascontiguousarray(np.c_[a,b],dtype='f')
  for key,wt in [('pairs',np.ones(n,'f')),('nodes',w2),('families',w)]:
   x=likelihood(f,y,wt,a.shape[1])
   for col,val in x.items():row[f'{name}.{key}.{col}']=val[n:]
 return np.column_stack(list(row.values())),list(row)
def inner(z,views,r,q,e):
 idx=np.r_[r,q];ep=np.r_[e,np.full(len(q),9)]
 out=None
 for j in range(10):
  ix=(ep==j);ref=r[(e//3!=j//3)&(e%3!=j%3)] if j!=9 else r
  exclude(z,ref,idx[ix])
  x,columns=transform(z,views,ref,idx[ix])
  if out is None:out=np.empty((len(idx),x.shape[1]),'f');keys=columns
  assert keys==columns
  out[ix]=x
 assert np.isfinite(out).all()
 return out,keys
def stand(x,n):
 a=x[:n]
 return np.clip((x-a.mean(0))/a.std(0).clip(1e-5),-4,4)
def fit_blend(x,n,y,alpha=.35):
 # Ridge logistic regression with per-group scale, fixed regularisation.
 a=stand(x,n).astype('d')/np.sqrt(x.shape[1])
 b=np.column_stack([a,np.ones(len(a))])
 scale=alpha/np.sqrt(n)
 def obj(beta):
  p=b[:n]@beta
  l=np.mean(np.logaddexp(0.,p)-p*y)
  g=b[:n].T@(expit(p)-y)/n
  g[:-1]+=scale*beta[:-1]
  return l+scale*.5*beta[:-1]@beta[:-1],g
 r=minimize(obj,np.zeros(b.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-9,'maxiter':100,'gtol':1e-7})
 assert np.isfinite(r.fun)
 return b@r.x,r.x
def combine(z,bank,keys,r,q,v,k):
 n=len(r);y=z['y'][r];out={};w={}
 for title,keep in [('location',lambda s:s.endswith('location') and 'interaction'not in s),
                    ('marginal',lambda s:'_drug_'in s or '_target_'in s),
                    ('relation',lambda s:'interaction'in s),
                    ('pairs',lambda s:'.pairs.'in s),
                    ('nodes',lambda s:'.nodes.'in s),
                    ('families',lambda s:'.families.'in s),
                    ('density',lambda s:True)]:
  a=bank[:,[i for i,s in enumerate(keys) if keep(s)]]
  p,c=fit_blend(a,n,y)
  out[title]=p[n:]
  w[title]=c
 # These 39 columns are each from a reference episode that excluded
 # both axes. The archived final model is never used in this fit.
 hist=v['x'+k]
 assert hist.shape==(len(bank),39) and np.isfinite(hist).all()
 f=stand(hist,n)
 g=stand(bank,n)
 for key,a in [('archive',f),('complete',np.c_[f,g*np.sqrt(f.shape[1]/g.shape[1])])]:
  p,c=fit_blend(a,n,y,alpha=.35*len(f[0])/len(a[0]))
  out[key]=p[n:];w[key]=c
 prior=z['primary'][q]
 for key,vv in [('density',.45),('complete',.35),('relation',.6),('marginal',.45)]:
  out['add_'+key]=prior+vv*out[key]
 return out,w
def run(slot):
 name,seed=choose(slot);tag=f'copula_{name}_{seed}';t=time.time()
 if (J/(tag+'.json')).is_file():verified(tag);return
 z,b=inputs(name,seed);v,a=previous(name,seed)
 views=projections(z);sol=dict(primary=z['primary'],static=z['static']);files=[]
 for fold,r,q in cells(z,seed):
  e=nested(z,v,fold,r,q)
  k=f'{fold//4}{fold%4}';f=M/'crossed'/tag/f'{k}.npz'
  if f.exists():
   d=read(f,'q','r','seed','names','x','source')
   assert np.array_equal(d['q'],q) and np.array_equal(d['r'],r) and d['seed']==seed and d['source']==sha(Path(__file__))
   out=dict(zip(d['names'],d['x'].T))
  else:
   bank,keys=inner(z,views,r,q,e)
   out,w=combine(z,bank,keys,r,q,v,k)
   save(f,q=q,r=r,seed=seed,source=sha(Path(__file__)),names=np.array(list(out)),x=np.column_stack(list(out.values())),keys=np.array(keys),**w)
  for key,s in out.items():
   if key not in sol:sol[key]=np.full(len(z['y']),np.nan)
   sol[key][q]=s
  files.append(f)
  stamp(tag,fold,'n',len(q),'seconds',round(time.time()-t,2))
 report(z,tag,sol,list(sol),{},files,source=b,episodes=a,seed=seed,sketch=SEED,seconds=time.time()-t)
if __name__=='__main__':
 with threadpool_limits(limits=TH):run(SLOT)
