"""Jointly model sampling regime and measured response during double exclusion."""
from base20 import *
import multiprocessing as mp
from scipy.special import logsumexp,softmax,expit
from scipy.optimize import minimize
import location20 as ancestor

HERE=RUN/'regime_a'
MODEL=Path(os.environ['XX'])/'models/crossed/regime_a'
DRUG=('drug_fp','drug_graph','drug_graph0','drug_graph2','drug_middle','drug_end')
PROTEIN=('prot_local','prot_esm','prot_protbert','prot_pattern','pair_curvature','pair_tr',
         'pair_quad','bio_molecular','bio_domain','bio_pathway','bio_cavity','bio_physical')
DIM=384
REG=2.5
GAMMA=('breadth','scope','repeat')

def normal(V):
 return V/np.sqrt((V*V).sum(1,keepdims=True)).clip(1.e-6)
def profile(keys,source,fit,landmark):
 # Per-coordinate normalisation uses training entities only, including
 # availability. Each row is independent of all other unknown entities.
 cols=[]
 for k in keys:
  a=A[k][np.ix_(source,landmark)].astype('f')
  r=a[fit]
  h=((a-r.mean(0))/np.maximum(r.std(0),.002)).clip(-6.,7.)
  cols.append(normal(h))
 return normal(sum(cols))

def view(z,bank,test,seed):
 rng=np.random.default_rng(seed)
 points=rng.choice(bank,DIM,replace=False)
 both=np.r_[bank,test]
 def endpoints(key,groups):
  source,loc=np.unique(z[key][both],return_inverse=True)
  fit=np.searchsorted(source,np.unique(z[key][bank]))
  selected=z[key][points]
  unit=[profile(k,source,fit,selected)for k in groups]
  return [v[loc.ravel()] for v in unit],fit,source
 d,df,dc=endpoints('drug',(DRUG[:1],DRUG[1:4],DRUG[4:]))
 p,pf,pc=endpoints('t',(PROTEIN[:4],PROTEIN[4:7],PROTEIN[7:]))
 def fusion(channel):
  mean=normal(sum(channel))
  # Emphasise agreement between views and retain unusual chemistry.
  high=normal(np.maximum(mean,0.)**2)
  return normal(.68*mean+.32*high)
 lig=fusion(d);prot=fusion(p)
 permutation=np.arange(len(pc))
 permutation[pf]=rng.permutation(pf)
 q=np.searchsorted(pc,z['t'][both])
 inv=np.empty(len(pc),int);inv[q]=np.arange(len(q))
 shuffle=prot[inv[permutation[q]]]
 assert np.array_equal(shuffle[len(bank):],prot[len(bank):])
 return lig,prot,shuffle,dict(support=points,protein_axis=pc,donors=permutation)
def cross(a,b):
 # The centre at column j refers to the same historical observation on both axes.
 product=a*b
 return np.column_stack([a,b,.90*normal(product)]).astype('f')
def strata(z,i,seed):
 d=z['drug'][i];g=z['dc'][i];t=z['t'][i];family=z['tc'][i]
 _,q,n=np.unique(d,return_inverse=True,return_counts=True);q=q.ravel()
 related=np.unique(np.column_stack([q,family]),axis=0)
 h=np.bincount(related[:,0])[q]
 _,at,k=np.unique(np.c_[g,t],axis=0,return_inverse=True,return_counts=True)
 width=n[q];repeats=k[at.ravel()]
 cats={'breadth':np.where(width==1,0,np.where(width<=3,1,2)),
       'scope':np.where(width==1,0,np.where(h==1,1,2)),
       'repeat':np.where(repeats>1,2,np.where(width==1,0,1))}
 # Indexing by observed support only, no knowledge of test composition.
 return {k:np.unique(v,return_inverse=True)[1].ravel()for k,v in cats.items()}

def regime(shape,x,kind,y,sample,penalty=REG):
 count=int(kind.max()+1)
 n=len(y)
 v=2*kind+y
 classes=2*count
 total=np.bincount(v,weights=sample,minlength=classes)
 assert (total>=0).all() and np.isclose(total.sum(),sample.sum())
 freq=(total+1.)/(total.sum()+classes)
 p0=np.log(freq)
 nfeat=x.shape[1]
 train=np.ascontiguousarray(x[:n],dtype='d')
 label=np.eye(classes)[v]
 def objective(theta):
  w=theta.reshape(nfeat,classes)
  logit=train@w+p0
  logit-=logsumexp(logit,axis=1)[:,None]
  loss=-sample@logit[np.arange(n),v]+.5*penalty*np.dot(theta,theta)
  grad=train.T@((np.exp(logit)-label)*sample[:,None])+penalty*w
  return loss,grad.ravel()
 initial=np.zeros(nfeat*classes)
 fit=minimize(objective,initial,method='L-BFGS-B',jac=True,
    options=dict(maxiter=155,maxcor=9,ftol=1.e-11,gtol=5e-6))
 assert np.isfinite(fit.fun) and np.abs(fit.jac).max()<.005,(fit.message,fit.nit,fit.fun,np.abs(fit.jac).max())
 weight=fit.x.reshape(nfeat,classes)
 vector=x[n:]@weight+p0
 assert vector.shape==(shape,classes) and np.isfinite(vector).all()
 sign=vector.reshape(shape,count,2)
 signed=sign[:,:,1]-sign[:,:,0]
 log=logsumexp(sign,axis=2)
 mix=softmax(log,axis=1)
 ratio=logsumexp(sign[:,:,1],axis=1)-logsumexp(sign[:,:,0],axis=1)
 np.testing.assert_allclose(expit(ratio),np.sum(expit(signed)*mix,axis=1),rtol=1e-10)
 fixed=freq.reshape(count,2).sum(1)
 prob=(expit(signed)@fixed).clip(1e-8,1.-1e-8)
 marginal=np.log(prob)-np.log1p(-prob)
 broad=logsumexp(sign[:,1:,1],axis=1)-logsumexp(sign[:,1:,0],axis=1) if count>1 else ratio
 sb=signed[:,-1]
 data=dict(joint=ratio,common=marginal,broad=broad,full=sb,composition=ratio-marginal,
           observed=mix[:,-1],tilt=broad-ratio)
 return data,dict(param=weight,prior=p0,counts=total),dict(epochs=int(fit.nit),loss=float(fit.fun),
  max_abs=float(np.abs(fit.jac).max()),counts=total.tolist(),categories=count)

def solve(task):
 tag,sd,c=task
 begin=time.monotonic()
 z,_=DATA[sd]
 i,j=cut(z['fold'],c)
 disjoint(z,i,j)
 name=f'{sd}_{c:02d}'
 out=HERE/'fits'/tag/(name+'.npz')
 model=MODEL/tag/(name+'.npz')
 receipt=out.with_suffix('.json')
 spec=dict(axes=AXES,ancestors=ancestor.PINS[tag],train=digest(i),test=digest(j),seed=sd,cell=c,code=CODE,
           dimension=DIM,penalty=REG,labels=digest(z['y'][i]))
 if receipt.exists():
  r=get(receipt)
  assert r['spec']==spec and sha(model)==r['model'] and sha(out)==r['forecast']
  return r
 init=int(sd*211+c*503)
 x,t,u,parameters=view(z,i,j,init)
 train=strata(z,i,init)
 y=z['y'][i].astype(int)
 assert np.array_equal(z['y'][i],y) and set(y)=={0,1}
 rng=np.random.default_rng(init+71)
 rows=np.arange(len(y))
 for k in (0,1):
  loc=rows[y==k]
  rows[loc]=rng.permutation(loc)
 # A reallocation within sign keeps every class size fixed.
 assert np.array_equal(y,y[rows])
 parameters.update(permuted=rows,train=i)
 record={};scores={}
 def fit(key,features,g,sample=None):
  if sample is None:sample=np.ones(len(y))
  z0,param,info=regime(len(j),features,g,y,sample)
  for m,v in param.items():parameters[key+'__'+m]=v
  for m,v in z0.items():scores[key+'__'+m]=v
  record[key]=info
 combined=cross(x,t)
 wrong=cross(x,u)
 fit('direct',combined,np.zeros_like(y))
 for key,g in train.items():
  parameters[key+'__regime']=g
  fit(key,combined,g)
  fit(key+'_shuffle',combined,g[rows])
  fit(key+'_swap',wrong,g)
  assert record[key+'_shuffle']['counts']==record[key]['counts']
 fit('drug',x,train['breadth'])
 fit('protein',t,train['breadth'])
 loc,n,count=np.unique(z['drug'][i],return_inverse=True,return_counts=True)
 unit=1./np.sqrt(count[n.ravel()])
 fit('moderate',combined,train['breadth'],unit/unit.mean())
 save(model,**parameters)
 save(out,held=j,names=np.asarray(list(scores)),x=np.column_stack(list(scores.values())))
 card=dict(key=name,spec=spec,model=sha(model),forecast=sha(out),fitted=record,train=len(i),test=len(j),
           seconds=time.monotonic()-begin)
 write(receipt,card)
 log('COMPLETE',tag,name,len(record),len(i),len(j),round(card['seconds'],1))
 return card
def assemble(tag,ledger):
 records={r['key']:r for r in ledger}
 assert len(records)==96
 data={}
 for sd,(z,p) in DATA.items():
  matrix={}
  for c in range(16):
   i,j=cut(z['fold'],c);key=f'{sd}_{c:02d}'
   report=records[key];path=HERE/'fits'/tag/(key+'.npz')
   assert sha(path)==report['forecast'] and report['spec']['train']==digest(i)
   v=array(path)
   np.testing.assert_array_equal(j,v['held'])
   for k,x in zip(v['names'].tolist(),v['x'].T,strict=True):
    if k not in matrix:matrix[k]=np.full(len(z['y']),np.nan)
    assert np.isnan(matrix[k][j]).all()
    matrix[k][j]=x
  assert all(np.isfinite(x).all()for x in matrix.values())
  s={k:p[k]for k in ('initial','reference','midpoint','point_base','aligned_independent','aligned_both_conditional')}
  a=s['aligned_independent'];h=s['aligned_both_conditional']
  def extract(g,term):return matrix[g+'__'+term]
  def avg(term,ext=''):return sum(extract(g+ext,term)for g in GAMMA)/len(GAMMA)
  base=extract('direct','joint')
  s.update(binary=base,compound_marginal=avg('joint'),conditional_response=avg('common'),
   marginal_gain=a+.50*avg('composition'),marginal_drug=h+.50*avg('composition'),
   reverse=a-.50*avg('composition'),relabel=a+.50*avg('composition','_shuffle'),
   receptor_swap=a+.50*avg('composition','_swap'),joint_fit=a+.50*(avg('joint')-base),
   marginal_replaced=a+.50*(avg('common')-base),toward_broad=a+.50*avg('tilt'),
   alternative=h+.50*avg('tilt'),reweighted=a+.50*(extract('moderate','joint')-extract('breadth','joint')),
   factor_effect=a+.50*(avg('joint')-avg('joint','_shuffle')),
   independent_mixed=.5*(a+h)+.50*avg('composition'),hidden_shift=a+.5*(avg('full')-avg('joint')))
  for g in list(GAMMA)+['drug','protein','moderate']:
   s[g+'_composition']=a+.5*extract(g,'composition')
   s[g+'_broad']=a+.5*extract(g,'tilt')
   s[g+'_wide']=a+.5*(extract(g,'full')-extract(g,'joint'))
   s[g+'_shift']=s['midpoint']+.5*extract(g,'composition')
  data[sd]=(z,s)
 sign_report(tag,HERE,data,'marginal_gain',CODE,ledger,['aligned_independent','aligned_both_conditional','relabel','receptor_swap','binary'])
def run(tag):
 global CODE,DATA,A,AXES
 CODE={k:sha(ROOT/k)for k in ('base20.py','score20.py','regime20.py','REGIME.md','location20.py','series20.py')}
 A,AXES=views(tag,[*DRUG,*PROTEIN])
 DATA=ancestor.read(tag)
 tasks=[(tag,sd,c) for sd in SEEDS for c in range(16)]
 if os.getenv('QUICK')=='1':return solve(tasks[0])
 with ProcessPoolExecutor(max_workers=min(THREADS,24),mp_context=mp.get_context('fork'))as pool:
  records=list(pool.map(solve,tasks))
 assemble(tag,records)
if __name__=='__main__':
 with threadpool_limits(1):
  for tag in sys.argv[1:]:run(tag)
