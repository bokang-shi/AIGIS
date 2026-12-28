"""Signed alternating path learning with simultaneous chemical and protein exclusion."""
from base20 import *
from scipy.sparse import csr_matrix
from scipy.special import softmax
import multiprocessing as mp
import lightgbm as lgb

NAME='trails_a'
HERE=RUN/NAME
STORE=Path(os.environ['XX'])/'models/crossed'/NAME
DR=('drug_fp','drug_graph','drug_graph0','drug_middle','drug_end')
PR=('prot_local','prot_esm','prot_protbert','bio_domain','bio_molecular','bio_pathway','bio_cavity','bio_physical')
ARMS=('chemical','partner','marginal','one','walk','shuffled','rank_drug','rank_protein','rank_shuffle')
def standard(x):
 return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1.e-5)

def distances(groups,query,bank):
 q=np.ix_(query,bank)
 z=None;summary=[]
 for key in groups:
  x=A[key][q].astype('f')
  summary.extend([x.mean(1),x.max(1),x.std(1)])
  x=standard(x).clip(-4,7)
  z=x if z is None else z+x
 return standard(z).clip(-5,8),np.column_stack(summary)
def kernel(score,width):
 return softmax(score*width,axis=1).astype('f')
def dot(a,b):
 return np.einsum('ij,ij->i',a,b)
def normal(d):
 return np.power(1.+d,-.5).astype('f')

def marginals(degree,count):
 pos=count;neg=degree-pos
 # Every value is measured on the reconstruction bank. A new ID has no count.
 return np.column_stack([np.log1p(degree),np.log1p(pos),np.log1p(neg),
     (pos+.5)/(degree+1.),(pos+1.)/(degree+3.),degree==1,(pos>0)&(neg>0),
     (degree>1)*(pos+.5)/(degree+1.),np.maximum(0.,np.minimum(pos,neg)-1)]).astype('f')

def measures(y,rows,cols,n,m):
 def vec(ix,value):return np.bincount(ix,weights=value,minlength=n if ix is rows else m).astype('f')
 u=vec(rows,np.ones(len(y)));v=vec(cols,np.ones(len(y)))
 a=vec(rows,y);b=vec(cols,y)
 links=[]
 for val in (np.ones(len(y)),2*y-1,y,1-y):
  w=(val*normal(u)[rows]*normal(v)[cols]).astype('f')
  x=csr_matrix((w,(rows,cols)),shape=(n,m),dtype='f')
  w=x.data;ix=np.repeat(np.arange(n),np.diff(x.indptr));jx=x.indices
  # M M^T M includes A,B,A,D and A,D,C,D. Both include A,D,A,D.
  single=w*(np.bincount(ix,weights=w*w,minlength=n)[ix]+np.bincount(jx,weights=w*w,minlength=m)[jx]-w*w)
  back=csr_matrix((single.astype('f'),jx,x.indptr),shape=(n,m))
  links.append((x,back))
 return marginals(u,a),marginals(v,b),links

def transport(a,b,links,ix,jx):
 out=[];long=[]
 for k,(x,back) in enumerate(links):
  # Apply the sparse homomorphism before expanding to the requested pairs.
  tx=(x.T@a.T).T
  pair=dot(tx[ix],b[jx])
  tri=dot(((x.T@(x@tx.T))-(back.T@a.T)).T[ix],b[jx])
  if k==0:den=pair.clip(1.e-6);dem=tri.clip(1.e-6)
  out.append(pair);long.append(tri)
  if k:
   out.extend([pair/den,pair/np.sqrt(den)])
   long.extend([tri/dem,tri/np.sqrt(dem),tri/dem-pair/den])
 return np.column_stack(out),np.column_stack(long)

def sequence(z,bank,target,seed):
 disjoint(z,bank,target)
 def ids(key):
  h,f=np.unique(z[key][bank],return_inverse=True);q,g=np.unique(z[key][target],return_inverse=True)
  return h,q,f.ravel(),g.ravel()
 d,qd,rows,ix=ids('drug');p,qp,cols,jx=ids('t')
 dm,pm,links=measures(z['y'][bank].astype('f'),rows,cols,len(d),len(p))
 rng=np.random.default_rng(seed)
 flip=rng.permutation(len(p))
 da,df=distances(DR[:1],qd,d);db,dg=distances(DR[1:],qd,d)
 ta,tf=distances(PR[:3],qp,p);tb,tg=distances(PR[3:],qp,p)
 drug=[df[ix],dg[ix]];protein=[tf[jx],tg[jx]];moved=[tf[jx],tg[jx]]
 direct=[];long=[];swap=[]
 for s,h,r in [(.83,da,ta),(1.74,.56*da+.44*db,.52*ta+.48*tb),(1.05,db,tb)]:
  a=kernel(h,s);b=kernel(r,s);alt=b[:,flip]
  drug.extend([(a@dm)[ix],(a@(dm**2))[ix],dot(a,a)[ix,None]])
  protein.extend([(b@pm)[jx],(b@(pm**2))[jx],dot(b,b)[jx,None]])
  moved.extend([(alt@pm)[jx],(alt@(pm**2))[jx],dot(alt,alt)[jx,None]])
  one,trails=transport(a,b,links,ix,jx)
  direct.append(one);long.append(trails)
  swap.extend(transport(a,alt,links,ix,jx))
 return {k:np.column_stack(x).astype('f') for k,x in zip(('chem','bio','moved','near','far','fake'),(drug,protein,moved,direct,long,swap))}

def fit(z,train,test,features,model,sd,save_to):
 keys=dict(chemical=('chem',),partner=('bio',),marginal=('chem','bio'),one=('chem','bio','near'),
   walk=('chem','bio','near','far'),shuffled=('chem','moved','fake'))
 used=keys[{ 'rank_drug':'walk','rank_protein':'walk','rank_shuffle':'shuffled'}.get(model,model)]
 f=np.column_stack([features[k]for k in used])
 options=dict(objective='binary',metric='None',learning_rate=.045,num_leaves=9,max_depth=5,
    lambda_l2=9.,max_bin=63,min_data_in_leaf=63,feature_fraction=.74,verbosity=-1,seed=int(sd),num_threads=1,
    deterministic=True,force_col_wise=True)
 group=None
 if model.startswith('rank_'):
  key='t' if model=='rank_protein' else 'drug'
  train=train[np.argsort(z[key][train],kind='stable')]
  _,group=np.unique(z[key][train],return_counts=True)
  assert 0<np.max(group)<10000
  options.update(objective='lambdarank',label_gain=[0,1],lambdarank_truncation_level=128,lambda_l2=3.)
 assert np.isfinite(f[train]).all()and np.isfinite(f[test]).all()
 d=lgb.Dataset(f[train],label=z['y'][train],group=group,free_raw_data=True)
 booster=lgb.train(options,d,num_boost_round=85)
 q=booster.predict(f[test],raw_score=True,num_threads=1)
 booster.save_model(str(save_to))
 if model=='chemical':
  ix=np.argsort(z['drug'][test],kind='stable')
  assert np.all((np.diff(q[ix])==0)|(np.diff(z['drug'][test][ix])!=0))
 return q

def validate_walk():
 rng=np.random.default_rng(62)
 u,v=np.where(rng.random((17,21))<.4)
 links=measures(rng.integers(0,2,len(u)).astype('f'),u,v,17,21)[-1]
 for m,correction in links:
  w=m.toarray().astype('d')
  for i,j in [(1,3),(3,8),(6,8)]:
   via=sum(w[i,b]*w[a,b]*w[a,j] for a in range(len(w))for b in range(w.shape[1])if a!=i and b!=j)
   assert abs(via-(w@w.T@w-correction.toarray())[i,j])<5e-7
 log('Explicit non-retracing path enumeration passed.')

def compute(task):
 tag,sd,c=task
 z,_=DATA[sd];now=time.time()
 name=f'{sd}_{c:02d}'
 root=HERE/'fits'/tag;root.mkdir(exist_ok=True,parents=True)
 dest=STORE/tag/name;dest.mkdir(exist_ok=True,parents=True)
 p=root/(name+'.npz');record=root/(name+'.json')
 i,j=cut(z['fold'],c)
 disjoint(z,i,j)
 spec=dict(assignment=sd,cell=c,sample=tag,axes=VIEW_HASH,source=CODE,train=digest(i),test=digest(j),
           y=digest(z['y'][i]),package=lgb.__version__)
 if record.exists():
  note=get(record)
  assert note['spec']==spec and note['file']==sha(p)
  for key,val in note['models'].items():assert sha(dest/key)==val
  return note
 design={}
 allocated=np.zeros(len(z['fold']),np.int32)
 names=np.unique(z['fold'][i])
 assert len(names)==9
 for role in [*names,c]:
  if role==c:bank,query=i,j
  else:
   inner,w=cut(z['fold'][i],role)
   bank,query=i[inner],i[w]
  g=sequence(z,bank,query,13*sd+int(role))
  if not design:
   design={k:np.full((len(allocated),x.shape[1]),np.nan,'f')for k,x in g.items()}
  for k,x in g.items():design[k][query]=x
  allocated[query]+=1
 assert (allocated[np.r_[i,j]]==1).all() and allocated.sum()==len(i)+len(j)
 out={};models={}
 for arm in ARMS:
  f=dest/(arm+'.txt')
  out[arm]=fit(z,i,j,design,arm,sd,f)
  assert np.isfinite(out[arm]).all()
  models[f.name]=sha(f)
 save(p,**out,train=i,test=j)
 note=dict(spec=spec,file=sha(p),models=models,features={k:digest(y[np.r_[i,j]])for k,y in design.items()},
           rows=[len(i),len(j)],seconds=time.time()-now)
 write(record,note)
 log('COMPLETE',tag,name,len(models),'%.1f'%note['seconds'])
 return note

def run(tag):
 global A,DATA,VIEW_HASH,CODE
 A,VIEW_HASH=views(tag,DR+PR)
 DATA=prepare(tag)
 CODE={k:sha(ROOT/k)for k in ('base20.py','trails20.py','TRAILS.md')}
 tasks=[(tag,sd,c)for sd in SEEDS for c in range(16)]
 with ProcessPoolExecutor(max_workers=THREADS,mp_context=mp.get_context('fork'))as pool:
  models=list(pool.map(compute,tasks))
 results={}
 for sd,(z,b)in DATA.items():
  s={k:b[k]for k in ('initial','reference','midpoint','point_base')}
  f={k:np.full(len(z['y']),np.nan)for k in ARMS}
  for c in range(16):
   pack0=array(HERE/'fits'/tag/f'{sd}_{c:02d}.npz')
   i,j=cut(z['fold'],c)
   np.testing.assert_array_equal(pack0['test'],j)
   np.testing.assert_array_equal(pack0['train'],i)
   for k in ARMS:f[k][j]=pack0[k]
  for k,v in f.items():
   assert np.isfinite(v).all()
   s[k]=v
   s[k+'_plus']=b['midpoint']+.32*v
  for aligned,name in [(True,'transport'),(False,'contrast')]:
   vote=.26*f['walk' if aligned else 'shuffled']+.31*f['rank_drug' if aligned else 'rank_shuffle']
   s[name]=b['midpoint']+vote
   s[name+'_balanced']=b['reference']+vote
  s['trail_only']=b['midpoint']+.45*(f['walk']-f['one'])
  s['interaction']=b['midpoint']+.45*(f['walk']-f['marginal'])
  s['joint_rank']=b['midpoint']+.23*(f['rank_protein']+f['rank_drug'])
  s['tradeoff']=b['midpoint']+.53*(b['point_base']-b['reference'])+.32*f['rank_protein']
  results[sd]=(z,s)
 sign_report(tag,HERE,results,'transport',CODE,models,['one','shuffled','contrast','walk'])
if __name__=='__main__':
 with threadpool_limits(limits=1):
  validate_walk()
  for tag in sys.argv[1:]:run(tag)
