"""Hermiticity, predictive variance and no transductive effects on a synthetic test."""
from space_gp18 import *

rng=np.random.default_rng(78782);n=180;m=49;r=np.arange(n);q=n+np.arange(m)
def draw(s):return rng.standard_normal(size=s)
def arr(n,m):return np.r_[rng.integers(n,size=180),rng.integers(n,n+m,size=49)]
z={'bits':rng.integers(256,size=(90,5,9)).astype('u1'),'esm':draw((35,2,19)),'ph':draw((35,12)),'drug':arr(70,20),'t':arr(25,10),'y':rng.integers(2,size=n+m)}
v={'ids':np.arange(90),'meta':np.zeros((90,7),'i4'),'shape':draw((90,120))};v['meta'][:11,6]=1
for k in ('topological','first','spread','mean'):v[k]=np.abs(draw((90,128)))
with threadpool_limits(2):
 bank=build(z,v,r,q,1197)
 bank2=build(z,v,r,q[:1],1197)
 for arm in ARMS:
  K=make(arm,bank);H=make(arm,bank2)
  np.testing.assert_allclose(H,K[:len(H)],atol=1.e-8)
  G=K[:n]
  assert abs(G-G.T).max()<1.e-7 and np.linalg.eigvalsh(G)[0]>-1.e-7
  y=z['y'][r].astype('d');a=solve(K,y)
  res=G@a['beta'];p=expit(res);inv=G+np.diag(1/(p*(1-p)))
  v0=14.-np.einsum('ij,ji->i',K[n:],np.linalg.solve(inv,K[n:].T))
  np.testing.assert_allclose(a['sd']**2,v0,atol=1.e-9)
  print(arm,len(a['trace']),a['gradient'])
