"""Conditional discrete choice for between- and within-receptor retrieval.

All 18,900 historical recipients compete for each observed historical query.
The forward loss treats unreported interactions as retrieval distractors.
Only measured opposite signs enter the conditional within-protein loss.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from series_fields18 import COLUMNS,LOCAL,BACKGROUND,SERIES,MIX
MODES=('single','centred','series','balanced','exposure','reverse','selective')
def components(query,target,reports,clusters,nfold=4):
 # Partition connected papers, observed receptor identities, and molecular
 # aliases without using the sign of any response. Clusters span identities.
 n=len(clusters)
 positions,documents=reports
 indexed=np.unique(target,return_inverse=True)[1].ravel()
 doc=np.unique(documents,return_inverse=True)[1].ravel()
 a=np.r_[query,positions,np.arange(n)]
 b=np.r_[n+indexed,n+indexed.max()+1+doc,n+indexed.max()+doc.max()+2+clusters]
 graph=coo_matrix((np.ones(len(a),bool),(a,b)),shape=(int(b.max())+1,)*2)
 count,m=connected_components(graph,directed=False)
 m=m[:n]
 assert np.array_equal(np.unique(m),np.arange(count))
 sizes=np.bincount(m)
 totals=np.zeros(nfold,'i8')
 labels=np.full(count,-1,'i4')
 for g in np.argsort(-sizes,kind='stable'):
  f=totals.argmin();labels[g]=f;totals[f]+=sizes[g]
 fold=labels[m]
 for f in range(nfold):
  for names,role in ((target,fold[query]),(documents,fold[positions]),(clusters,fold)):
   assert not np.intersect1d(names[role==f],names[role!=f]).size
 return m,fold
def class_weights(q,t,g,name):
 # First give equal total mass to every active-bearing molecule. For less
 # frequent proteins and underrepresented papers, reweight the increments.
 wi=1./np.bincount(q)[q]
 if name in ('balanced','exposure','reverse','selective'):
  prevalence=np.bincount(t,weights=wi)[t]
  groups=np.bincount(g[q],weights=wi)[g[q]]
  wi=wi/(1.+prevalence)**.56/(3.+groups)**.23
 return wi/wi.sum()
def signed_pairs(features,query,target,y,use):
 # Within-receptor active/weak discrimination has no unmeasured examples.
 # Each receptor receives equal weight. Repeated chemistry stays in-fold.
 parts=[];weights=[]
 for k in np.unique(target[use]):
  allow=use&(target==k)
  a=query[allow&(y==1)];b=query[allow&(y==0)]
  if not len(a)*len(b):continue
  pairs=(features[a,k][:,None,:]-features[b,k][None,:,:]).reshape(-1,features.shape[-1])
  parts.append(pairs);weights.append(np.full(len(pairs),1./len(pairs)))
 if not parts:return np.empty((0,features.shape[-1]),'f8'),np.empty(0)
 return np.concatenate(parts).astype('f8'),np.concatenate(weights)/len(weights)
def reduce_affinity(x,theta):
 # Staged BLAS accumulation avoids loss of significance on millions of
 # nearly cancelling positive and negative terms.
 if x.shape[-1]!=len(theta):raise ValueError('Coefficient length')
 return x.reshape(-1,len(theta))@theta.astype(x.dtype)
def moments(x,weights,step=131072):
 p=x.shape[-1];w=weights.ravel()
 y=x.reshape(-1,p)
 z=np.zeros(p,'f8')
 for j in range(0,len(y),step):
  block=slice(j,j+step)
  z+=y[block].T@w[block]
 return z
def prototype():
 x=np.zeros(len(COLUMNS),'f8')
 x[0]=1.;x[1:6]=MIX;x[COLUMNS.index('penalty')]=.34
 return x
def standard(x,include):
 # Select a deterministic, sign-blind sample of the training cells.
 rows=np.flatnonzero(include);width=x.shape[1];n=len(rows)*width
 ix=np.linspace(0,n-1,min(120000,n),dtype=int)
 return x[rows[ix//width],ix%width].astype('f8').std(0).clip(.23,4.)
def objective(x,query,target,y,components0,include,tag,pair_data,scale):
 assert tag in MODES and x.ndim==3 and x.flags.c_contiguous
 n,k,p=x.shape
 select=include[query]
 if tag!='exposure':select&=y==1
 q,t=query[select],target[select]
 assert len(q)and t.max()<k
 freq=class_weights(q,t,components0,tag)
 sample=np.bincount(q,weights=freq,minlength=n)
 assert abs(sample.sum()-1.)<1.e-10
 # An explicit cross-task term retrieves molecules given the held receptor.
 reverse=.38 if tag=='reverse'else .15 if tag=='selective'else 0.
 contrast=.68 if tag=='selective'else 0.
 truth=np.sum(x[q,t]*freq[:,None],axis=0)
 ids=np.unique(t)
 w=np.bincount(t,weights=freq,minlength=k)[ids]
 subset=None
 if reverse:
  subset=np.ascontiguousarray(x[np.flatnonzero(include)[:,None],ids[None,:]])
 change,weight=pair_data
 params=prototype()
 length=len(LOCAL)if tag=='single'else len(LOCAL)+len(BACKGROUND)if tag=='centred'else p
 tune=np.arange(length)
 # Use the same penalty and matched prior for all field ablations.
 penalty=.085
 def unpack(v):
  theta=params.copy()
  theta[tune]+=v/scale[tune]
  return theta
 def optimize(v):
  theta=unpack(v)
  def partition(features,totals,direction):
   shape=features.shape[:-1]
   # Float32 forward passes preserve throughput. Final means and parameter
   # gradients accumulate in float64 over blocks.
   local=reduce_affinity(features,theta).reshape(shape)
   limit=local.max(axis=direction,keepdims=True)
   local-=limit
   np.exp(local,out=local)
   denom=local.sum(axis=direction,keepdims=True,dtype='f8')
   score=totals@(np.log(denom)+limit).ravel()-truth@theta
   local*=((totals.reshape(denom.shape))/denom).astype(local.dtype)
   derivative=moments(features,local)-truth
   return score,derivative
  pre,grad=partition(x,sample,1)
  if reverse:
   score2,deriv2=partition(subset,w,0)
   pre+=reverse*score2;grad+=reverse*deriv2
  if contrast and len(weight):
   signed=change@theta
   pre+=contrast*(weight@np.logaddexp(0.,-signed))
   grad-=contrast*(change.T@(weight*expit(-signed)))
  loss=pre+.5*penalty*(v@v)
  result=grad[tune]/scale[tune]+penalty*v
  if not np.isfinite(loss)or not np.isfinite(result).all():raise ValueError('Invalid conditional fit')
  return loss,result
 return optimize,unpack,tune
def fit(x,query,target,y,components0,include,name,contrasts,scale,steps=32):
 loss,unpack,active=objective(x,query,target,y,components0,include,name,contrasts,scale)
 init=np.zeros(len(active),'f8')
 start,g0=loss(init)
 solution=minimize(loss,init,method='L-BFGS-B',jac=True,bounds=[(-2.,2.)]*len(init),
           options={'maxiter':steps,'ftol':2.e-6,'gtol':2.e-4,'maxls':10,'maxcor':9})
 theta=unpack(solution.x)
 assert solution.fun<=start+2.e-6 and np.isfinite(theta).all()
 return theta,dict(status=int(solution.status),iterations=int(solution.nit),calls=int(solution.nfev),
      objective=float(solution.fun),initial=float(start),message=str(solution.message),
      peak_gradient=float(np.max(abs(solution.jac))),active=len(active))
def forecast(theta):
 # Parameter-space mixtures preserve full-axis continuous utility.
 assert all(k in theta for k in MODES)
 out=dict(theta)
 out.update(event=prototype())
 out['event'][COLUMNS.index('penalty')]=0.
 out['collective']=.42*theta['series']+.23*theta['balanced']+.15*theta['selective']+.20*theta['reverse']
 out['specialist']=.50*theta['reverse']+.25*theta['balanced']+.25*theta['selective']
 out['mixture']=.33*theta['single']+.47*out['collective']+.20*out['event']
 return out
