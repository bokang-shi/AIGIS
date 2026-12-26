"""Exact training-pair kernel and Laplace logistic classifier on development prefixes."""
from split18 import *
from scipy.linalg import cholesky,cho_solve,solve_triangular
from scipy.special import expit
from threadpoolctl import threadpool_limits
import gc

# All arms have intercept variance 4. Additive and product kernels have equal diagonal.
ARMS=['ligand','protein','additive','finger','topological','first','mean','geometry','shuffled','fusion','scrambled','fusion_add']
LIMIT=18
BINS=32
PARTS=4
def normalized(x):
 x=np.asarray(x,'d')
 sq=np.linalg.norm(x,axis=1)
 return np.column_stack((x/np.maximum(1.e-12,sq[:,None]),(sq<1.e-12)*1.))
def shape_map(x,ref,kind):
 x=x.astype('d')
 assert np.isfinite(x).all()
 if kind=='hist':
  assert np.min(x)>=0
  idf=1.+np.log((1.+len(ref))/(1.+np.count_nonzero(x[ref],0)))
  x=np.sqrt(x*idf)
  x=normalized(x)
 elif kind=='usr':
  med=np.median(x[ref],axis=0)
  std=np.quantile(np.abs(x[ref]-med),.75,axis=0)
  x=np.clip((x-med)/np.maximum(1.e-4,std),-4.,4.)
 return normalized(x-x[ref].mean(0))
def similarity(x,a,b):
 v=x[a]@x[b].T
 # Sum of a linear component and a radial component.
 return .55*v+.45*np.exp(2.4*(v-1.))
def permute(meta,ids,rng):
 p=np.arange(len(meta))
 good=ids[meta[ids,6]==0]
 # Adjacent blocks by size and rotatable bonds. Never map across the split.
 for m in np.array_split(good[np.lexsort((rng.random(len(good)),meta[good,1],meta[good,0]//3))],max(1,len(good)//BINS)):
  if len(m)>1:
   cyc=rng.permutation(m);p[cyc]=np.roll(cyc,1)
 assert np.array_equal(np.sort(p[ids]),ids)
 return p
def build(z,v,r,q,seed):
 def rel(key):
  a,b=z[key][np.r_[r,q]],z[key][r]
  i,x=np.unique(a,return_inverse=True);j,u=np.unique(b,return_inverse=True)
  assert not np.intersect1d(a[len(r):],j).size
  return i,j,x.ravel(),u.ravel()
 a,b,c,d=rel('t')
 views=[z['esm'][:,0],z['esm'][:,1],z['ph']]
 t=sum(similarity(shape_map(x,b,'seq'),a,b)/len(views) for x in views)
 t=t[c[:,None],d]
 i,j,ii,jj=rel('drug')
 fp=0.
 for k in range(z['bits'].shape[1]):
  raw=np.unpackbits(z['bits'][:,k],axis=1).astype('d')
  size=raw.sum(1);g=raw[i]@raw[j].T
  denom=size[i,None]+size[j]-g
  fp=fp+np.divide(g,denom,out=np.ones_like(g),where=denom>0)/z['bits'].shape[1]
 del raw,g,denom
 meta=v['meta']
 assert np.array_equal(v['ids'],np.arange(len(meta)))
 wrong=permute(meta,j,np.random.default_rng(seed))
 assert np.array_equal(wrong[z['drug'][q]],z['drug'][q])
 def view(k):
  x=v[k].copy()
  if k in ('first','mean'):x[meta[:,6]!=0]=v['topological'][meta[:,6]!=0]
  y=shape_map(x,j,'usr'if k=='shape'else'hist')
  return similarity(y,i,j)
 topo=view('topological');one=view('first');avg=view('mean')
 geo=.60*avg+.15*view('spread')+.25*view('shape')
 misplaced=geo[np.searchsorted(i,wrong[i])[:,None],np.searchsorted(j,wrong[j])]
 matrix=dict(finger=fp,topological=topo,first=one,mean=avg,geometry=geo,shuffled=misplaced,
             fusion=.5*fp+.20*topo+.30*geo,scrambled=.5*fp+.20*topo+.30*misplaced)
 return matrix,t,ii,jj,wrong
def make(arm,bank):
 matrix,t,ii,jj,_=bank
 if arm=='protein':return 4.+10.*t
 key='fusion'if arm in ('ligand','fusion_add')else'finger'if arm=='additive'else arm
 d=matrix[key][ii[:,None],jj]
 if arm=='ligand':return 4.+10.*d
 if arm in ('additive','fusion_add'):return 4.+6.25*d+3.75*t
 return 4.+2.5*d+1.5*t+6.*d*t
def objective(f,a,y):
 return .5*f.dot(a)+np.logaddexp(0.,(1.-2.*y)*f).sum()
def solve(k,y,return_cov=True):
 # Solve the full-n logistic posterior mode without inverting the pair kernel.
 # W is the diagonal logistic curvature. B = I + sqrt(W) K sqrt(W).
 n=len(y)
 assert k.shape[1]==n and np.isfinite(k).all()and np.max(abs(k.diagonal()-14.))<1.e-6
 gram=k[:n];held=k[n:]
 a=np.zeros(n);f=a.copy()
 loss=objective(f,a,y);trace=[loss]
 for it in range(LIMIT):
  p=expit(f);w=p*(1-p);s=np.sqrt(w)
  b=w*f+y-p
  c=gram*s[:,None];c*=s
  c.flat[::n+1]+=1.
  L=cholesky(c.T,lower=True,overwrite_a=True,check_finite=False)
  g=b-s*cho_solve((L,True),s*(gram@b),check_finite=False)
  direction=g-a
  slope=(a+p-y)@gram@direction
  df=gram@direction
  step=1.
  for _ in range(24):
   trial=objective(f+step*df,a+step*direction,y)
   if trial<=loss+1.e-4*step*slope+1.e-10:break
   step*=.5
  else:raise ArithmeticError('No descent')
  a+=step*direction;f+=step*df
  loss=trial;trace.append(loss)
  delta=np.max(abs(a+expit(f)-y))
  if delta<5.e-7:break
  del L,c
 assert delta<2.e-5 and np.max(abs(f-gram@a))<1.e-7,(delta,trace)
 mean=held@a
 if not return_cov:return mean,a
 # Recompute the curvature at the final iterate for the Laplace variance.
 del L,c
 p=expit(f);s=np.sqrt(p*(1.-p));c=gram*s[:,None];c*=s
 c.flat[::n+1]+=1.
 L=cholesky(c.T,lower=True,overwrite_a=True,check_finite=False)
 h=solve_triangular(L,(held*s).T,lower=True,check_finite=False,overwrite_b=True)
 v=14.-np.einsum('ij,ij->j',h,h)
 assert np.min(v)>-1.e-6 and np.max(v)<=14.000001
 adj=mean/np.sqrt(1.+np.pi/8.*v.clip(0.))
 assert np.isfinite(adj).all()
 return dict(eta=mean,beta=a,sd=np.sqrt(v.clip(0.)),adj=adj,iterations=it+1,trace=trace,gradient=delta)
def job(name,seed,part):return f'space_gp_{name}_{seed}_{part}'
def cellpath(name,seed,fold):return O/'crossed/space_gp'/name/str(seed)/(str(fold)+'.npz')
def signature(name,seed,data_id,receipt):
 return dict(check=sha(Path(__file__)),data=name,allocation=seed,bank=data_id,features=receipt,arms=ARMS)
def check_resume(p,r,q,sign):
 blob=load(p.with_suffix('.json'))
 assert sha(p)==blob['sha256']and blob['spec']==sign
 s=read(p,'train','order','adj')
 assert np.array_equal(s['train'],r)and np.array_equal(s['order'],q)
 assert s['adj'].shape==(len(q),len(ARMS))and np.isfinite(s['adj']).all()
def main(slot,probe=False):
 assert not LOCAL and SCOPE=='publication'
 name,seed=choose((slot-1)//PARTS+1)
 part=(slot-1)%PARTS;tag=job(name,seed,part)
 if not probe and (J/(tag+'.json')).is_file():verified(tag);return
 z,source=inputs(name,seed,True)
 # The merged features are the only geometric inputs.
 manifest=verified('conf3d_merge');f=O/'crossed/space'/(name+'.npz')
 match=manifest['files'][str(f.relative_to(R))]
 v=read(f)
 sign=signature(name,seed,source,match)
 files=[]
 del z['graph'],z['properties']
 for fold,r,q in cells(z,seed):
  if fold%PARTS!=part:continue
  p=cellpath(name,seed,fold);idx=p.with_suffix('.json')
  files.extend([p,idx])
  if not probe and idx.exists():
   check_resume(p,r,q,sign);continue
  st=time.time();bank=build(z,v,r,q,2302291+seed*29+fold)
  stamp('features',name,seed,fold,len(r),len(q),time.time()-st)
  parts=[];history=[]
  for arm in (['fusion','shuffled']if probe else ARMS):
   t0=time.time();k=make(arm,bank)
   sol=solve(k,z['y'][r].astype('d'))
   np.testing.assert_allclose(sol['eta'],k[len(r):]@sol['beta'],atol=1.e-9)
   history.append({k:sol[k]for k in ('iterations','trace','gradient')})
   stamp('fitted',name,seed,fold,arm,sol['iterations'],float(sol['gradient']),time.time()-t0)
   parts.append(sol);del k
  if probe:return
  raw={key:np.column_stack([sol[key]for sol in parts])for key in ['beta','eta','sd','adj']}
  save(p,train=r,order=q,perm=bank[-1],**raw)
  write(idx,dict(sha256=sha(p),spec=sign,diagnostic=history,wall=time.time()-st))
  check_resume(p,r,q,sign)
  del bank,raw,parts;gc.collect()
 assert len(files)==8
 done(tag,files,part=part,spec=sign)
if __name__=='__main__':
 with threadpool_limits(TH):
  main(SLOT,'--probe'in sys.argv)
