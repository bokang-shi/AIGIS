"""Conditional logistic nuisance scores plus target-specific posterior modes.

Each address is an observation opportunity. The response head fits measured
signs only, with unreported pairs absent. The normalized-active head predicts
the fractional AP weight before any earlier selected activations. Receptor
effects are estimated on the permitted training queries, holding chemistry
coefficients fixed. No effect depends on other query molecules during scoring.
"""
from prefix_fit18 import *
from intercept_registry18 import ROLE,metadata

TARGETS=('report','sign','mass')
SCHEMES=('equal','entity','shared','rewired','dense')
ARM=('ordinary','omission','identity','atlas_multi','atlas_single','context_dense','context_paper')
REPLICATES=24
GLM_LAMBDA=8.
NEIGHBORS=12
SYSTEM='receptor-against-chemistry-1'

def positions(columns):
 # Keep genuine historical models only. All use the registered role checks.
 keys=list(columns[:54])
 for arm in ARM:
  keys.extend([arm+'_'+label for label in ('posterior','active','observed','sign')])
 assert len(keys)==len(set(keys))==54+len(ARM)*4
 return np.asarray([columns.index(k)for k in keys],'i4')
def basis(raw,columns):
 """The query molecule and its fixed original 18 nominees define every term."""
 mask=positions(columns)
 u=raw.index_select(-1,torch.as_tensor(mask,device=raw.device,dtype=torch.long))
 x=u.flatten(0,1).to(torch.float64)
 rank=torch.arange(CUT,device=x.device).repeat(len(raw))
 # Explicit rank terms and low-dimensional saturating effects. No group,
 # publication, target identity or date appears in the nuisance basis.
 onehot=(rank[:,None]==torch.arange(CUT-1,device=x.device)[None,:])
 selected=['leader','first','record','anchor','order','mol_log','adjust_log',
      'state_log','attention_log','local_pos','local_neg','support','contact','conflict',
      'measured','nearest','native_gap_0','native_gap_1','historical_molecule_conditional']
 ix=[columns.index(k)for k in selected]
 assert all(mask[i]==i for i in ix)
 f=x[:,ix]
 z=torch.cat((torch.ones_like(x[:,:1]),x,onehot,f.abs(),f*(rank==0).double()[:,None]),1)
 assert z.dtype==torch.float64 and torch.isfinite(z).all()
 return z

def solve_spd(matrix,rhs):
 l=torch.linalg.cholesky(matrix)
 return torch.cholesky_solve(rhs[:,None],l).flatten()
def evaluate(x,b,y,w,ridge):
 z=x@b
 return torch.dot(w,F.softplus(z,threshold=40.)-y*z)+.5*torch.dot(ridge,b.square())
def step_loss(objective,delta,predicted,previous,beta):
 assert torch.isfinite(previous)and torch.isfinite(delta).all()
 step=1.
 # Damped Newton step. Numerical slack is proportional to the fitted loss.
 for _ in range(36):
  candidate=beta-step*delta
  current=objective(candidate)
  if current<=previous-1.e-4*step*predicted+max(float(previous),1.)*1.e-13:
   return candidate,current,step
  step*=.5
 raise ArithmeticError('failed logistic line search')
def logistic(x,y,w,penalty=GLM_LAMBDA):
 assert x.dtype==torch.float64 and y.dtype==w.dtype==x.dtype
 assert x.ndim==2 and y.shape==w.shape==(x.shape[0],)
 assert (x[:,0]==1.).all()and (y>=0.).all()and(y<=1.).all()and (w>0).all()
 m=x.shape[1];device=x.device
 ridge=torch.full((m,),penalty,dtype=x.dtype,device=device);ridge[0]=1.e-4
 beta=torch.zeros(m,dtype=x.dtype,device=device)
 beta[0]=torch.logit((w@y)/w.sum(),eps=1.e-6)
 objective=lambda b:evaluate(x,b,y,w,ridge)
 current=objective(beta);initial=float(current)
 for i in range(40):
  p=torch.sigmoid(x@beta)
  grad=x.T@(w*(p-y))+ridge*beta
  fisher=w*p*(1.-p)
  h=x.T@(x*fisher[:,None])
  h.diagonal().add_(ridge)
  delta=solve_spd(h,grad)
  decrement=grad@delta
  if decrement<1.e-12:break
  beta,current,_=step_loss(objective,delta,decrement,current,beta)
 assert float(decrement)<1.e-9 and current<=initial+1.e-7
 return beta,dict(steps=i+1,initial=initial,final=float(current),gradient=float(grad.abs().max()),decrement=float(decrement),columns=m)

def posterior(base,y,w,t,precision):
 # Deterministic grouped sums with stable target sorting. The full Gaussian
 # precision is used only for the shared and support-matched graph controls.
 assert base.dtype==w.dtype==y.dtype==precision.dtype==torch.float64 and t.dtype==torch.long
 n=precision.shape[0];diagonal=precision.ndim==1
 assert precision.shape==((n,)if diagonal else(n,n))
 assert base.shape==y.shape==w.shape==t.shape and t.min()>=0 and t.max()<n
 order=torch.argsort(t,stable=True);key=t[order]
 ptr=torch.searchsorted(key,torch.arange(n+1,device=t.device))
 assert int(ptr[-1])==len(t)
 base=base[order];y=y[order];w=w[order];t=key
 def collect(u):
  z=torch.cat((u.new_zeros(1),u.cumsum(0)))[ptr]
  return z[1:]-z[:-1]
 def reg(v):return v*precision if diagonal else precision@v
 def objective(v):
  z=base+v[t]
  return torch.dot(w,F.softplus(z,threshold=40.)-y*z)+.5*torch.dot(v,reg(v))
 theta=torch.zeros(n,dtype=w.dtype,device=w.device)
 current=objective(theta);initial=float(current)
 for j in range(36):
  p=torch.sigmoid(base+theta[t])
  grad=collect(w*(p-y))+reg(theta)
  diag=collect(w*p*(1.-p))
  if diagonal:
   h=precision+diag;delta=grad/h
  else:
   h=precision.clone();h.diagonal().add_(diag);delta=solve_spd(h,grad)
  decrement=grad@delta
  if decrement<1.e-12:break
  theta,current,_=step_loss(objective,delta,decrement,current,theta)
 assert float(decrement)<1.e-9 and current<=initial+1.e-7
 if diagonal:sd=h.rsqrt()
 else:sd=torch.cholesky_inverse(torch.linalg.cholesky(h)).diagonal().sqrt()
 assert (sd>0.).all()and(sd<=1.00001).all()
 return theta,sd,dict(steps=j+1,initial=initial,final=float(current),gradient=float(grad.abs().max()),decrement=float(decrement),
       locations=n,opportunities=int((diag>1.e-8).sum()),nonzero=int((theta.abs()>1.e-5).sum()),
       posterior_mean=float(theta.mean()),posterior_sd=float(theta.std()),mean_sd=float(sd.mean()))

def biology(link):
 # Identity plus a normalized nearest-receptor profile. The prior variance
 # of each receptor is one, including receptors lacking protein links.
 # Isolated receptors receive an independent effect only.
 x=link[:,:,:5].double().mean(2);x.diagonal().zero_()
 ids=torch.argsort(-x,dim=1,stable=True)[:,:NEIGHBORS]
 w=torch.zeros_like(x);w.scatter_(1,ids,torch.gather(x,1,ids))
 w=w/(w.square().sum(1,keepdim=True).sqrt().clamp(min=1.e-12))
 w.diagonal().add_(1.)
 k=w@w.T;k.diagonal().add_(1.)
 d=k.diagonal().rsqrt();cov=d[:,None]*k*d[None,:]
 p=torch.cholesky_inverse(torch.linalg.cholesky(cov))
 assert torch.isfinite(p).all()
 return p
def shuffles(t,seed,n=T,repeats=REPLICATES):
 # Match opportunities within consecutive sets of eight after sorting by
 # training nominations. Preserve the no-opportunity stratum exactly.
 counts=np.bincount(np.asarray(t).ravel(),minlength=n)
 rng=np.random.default_rng(seed)
 order=np.lexsort((rng.random(n),counts))
 blocks=[]
 for ix in [order[counts[order]==0],order[counts[order]>0]]:
  if not len(ix):continue
  size=max(1,len(ix)//8);blocks+=list(np.array_split(ix,size))
 counter=np.tile(np.arange(n,dtype='i4'),(repeats,1))
 for j in range(repeats):
  for ix in blocks:
   if len(ix)>1:
    p=rng.permutation(ix)
    counter[j,p]=np.roll(p,1)
  np.testing.assert_array_equal(np.sort(counter[j]),np.arange(n))
  np.testing.assert_array_equal(counts[counter[j]]>0,counts>0)
 return counter,counts
def fixture():
 torch.set_num_threads(1);np.random.seed(19);torch.manual_seed(19)
 n,t,d=800,23,12
 x=torch.randn(n,d,dtype=torch.float64);x[:,0]=1
 target=torch.randint(t,(n,),dtype=torch.int64)
 y=(torch.rand(n)<torch.sigmoid(.5*x[:,1]+.4*x[:,2]-1.4+torch.linspace(-1,1,t)[target])).double()
 weights=.1+torch.rand_like(y)
 beta,h=logistic(x,y,weights)
 assert h['final']<h['initial']
 value=x@beta
 independent=torch.ones(t,dtype=torch.float64)
 z,sd,note=posterior(value,y,weights,target,independent)
 v,s,proof=posterior(value,y,weights,target,torch.diag(independent))
 torch.testing.assert_close(z,v,rtol=1.e-9,atol=1.e-10);torch.testing.assert_close(s,sd,rtol=1.e-9,atol=1.e-10)
 adj=torch.rand((t,t,5))
 prior=biology(adj)
 ix=torch.randperm(n)
 state,err,rec=posterior(value[ix],y[ix],weights[ix],target[ix],prior)
 alt,err2,other=posterior(value,y,weights,target,prior)
 torch.testing.assert_close(state,alt,rtol=1.e-9,atol=1.e-10)
 torch.testing.assert_close(err,err2,rtol=1.e-9,atol=1.e-10)
 perm,counts=shuffles(target.numpy(),11,t)
 assert (perm!=np.arange(t)).all()
 # Independent first-order optimality check via autograd.
 b=alt.clone().requires_grad_();score=value+b[target]
 loss=(weights*F.binary_cross_entropy_with_logits(score,y,reduction='none')).sum()+.5*b@prior@b
 loss.backward();assert b.grad.abs().max()<1.e-5
 log('posterior checks',h['steps'],note['steps'],rec['steps'],float(b.grad.abs().max()))
if __name__=='__main__':fixture()
