"""Phase XVIII paired metric influence functions, including ties."""
import numpy as np
import coldmetric
def influence(y,x):
 # Derivatives wrt individual observation weights, including ties.
 order=np.argsort(-x,axis=0,kind='stable')
 obs=y[order].astype('d');n,p=len(y),int(y.sum());m=x.shape[1]
 assert 0<p<n
 result=np.zeros((n,m,2),'d')
 def right_wins(left,right):
  a=np.sort(right)
  return .5*(np.searchsorted(a,left,'left')+np.searchsorted(a,left,'right'))/len(a)
 for j,a in enumerate(x.T):
  hit=y==1
  for g,z in ((hit,a),(~hit,-a)):
   win=right_wins(z[g],z[~g])
   result[g,j,0]=(win-win.mean())/len(win)
  ix=order[:,j];v=a[ix];positive=obs[:,j]
  _,g,count=np.unique(-v,return_counts=True,return_inverse=True);g=g.ravel()
  mass=np.bincount(g,weights=positive,minlength=len(count))
  total=count.cumsum();pr=mass.cumsum()/total
  avg=mass@pr/p
  rev=lambda v:np.cumsum(v[::-1])[::-1]
  u=(positive*(pr[g]-avg+rev(mass/total)[g])-rev(pr*mass/total)[g])/p
  result[ix,j,1]=u
 assert np.max(np.abs(result.sum(0)))<2.e-8
 return result
def verify_score():
 rng=np.random.default_rng(99134);x=rng.integers(-4,6,size=(103,4)).astype('d');y=rng.integers(0,2,len(x))
 def weighted(ix,j):
  z=np.ones(len(x));z[ix]+=j
  h=x[:,None,:]>=x[None,:,:]
  a=np.einsum('ijk,i->jk',h,z*y)
  b=np.einsum('ijk,i->jk',h,z)
  ap=(z*y)@(a/b)/np.sum(z*y)
  h=(h+(x[:,None,:]>x[None,:,:]).astype('f'))*.5
  auc=(z*(1-y))@np.einsum('ijk,i->jk',h,z*y)/(np.sum(z*y)*np.sum(z*(1-y)))
  return np.stack([auc,ap],1)
 truth=weighted(0,0)
 np.testing.assert_allclose(truth,coldmetric.curves(y,x).T)
 d=influence(y,x)
 for i in (0,5,7,9,55,76,102):
  numeric=(weighted(i,1.e-5)-weighted(i,-1.e-5))/(2.e-5)
  np.testing.assert_allclose(d[i],numeric,atol=2.e-9)
def scatter(category,wt):
 _,idx=np.unique(category,return_inverse=True)
 n=idx.max()+1
 z=np.zeros((n,*wt.shape[1:]),'d')
 np.add.at(z,idx.ravel(),wt)
 return np.sum(z*z,axis=0)*n/(n-1)
