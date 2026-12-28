"""Repeated latent-transfer analogies on the two source panels; one forecast per held pair."""
import trails20 as t
from base20 import *
import multiprocessing as mp
import lightgbm as lgb

NAME='trails_b'
HERE=RUN/NAME
STORE=Path(os.environ['XX'])/'models/crossed'/NAME
REPS=6
COEX={'bindingdb':'4a58871a029c8523d4a0607af6414e8c9fe0affb279b0d280657863a60b291b7',
      'biosnap':'7a4a7c4dcc6274365c2ecf72fd426ab89054db80cad7ac61646bfb779807a3e9'}

def labels(key,rng):
 _,inv,count=np.unique(key,return_inverse=True,return_counts=True)
 # Shuffle blocks of similar mass, do not use labels.
 order=np.argsort(-count*rng.uniform(.71,1.33,len(count)),kind='stable')
 x=np.empty(len(count),int)
 code=np.argsort(rng.random(((len(count)+2)//3,3)),axis=1).ravel()
 x[order]=code[:len(x)]
 return x[inv.ravel()]

def compute(task):
 tag,sd,c,r=task
 z,_=DATA[sd];now=time.time()
 name=f'{sd}_{c:02d}_{r}'
 root=HERE/'fits'/tag;root.mkdir(exist_ok=True,parents=True)
 dest=STORE/tag/name;dest.mkdir(exist_ok=True,parents=True)
 p=root/(name+'.npz');record=root/(name+'.json')
 i,j=cut(z['fold'],c);disjoint(z,i,j)
 seed=9017*sd%1000000000+7919*r+61*c
 rng=np.random.default_rng(seed)
 d=labels(z['dc'][i],rng)
 u=labels(z['tc'][i],rng)
 spec=dict(assignment=sd,cell=c,rep=r,sample=tag,axes=VIEW_HASH,source=CODE,train=digest(i),test=digest(j),
           seed=seed,inner=digest(3*d+u),y=digest(z['y'][i]),package=lgb.__version__)
 if record.exists():
  card=get(record)
  assert card['spec']==spec and card['file']==sha(p)
  for key,val in card['models'].items():assert sha(dest/key)==val
  return card
 design={};counts=[]
 allocated=np.zeros(len(z['fold']),np.int32)
 for role in range(10):
  if role==9:bank,query=i,j
  else:
   bank=i[(d!=role//3)&(u!=role%3)]
   query=i[(d==role//3)&(u==role%3)]
   if not len(query):continue
  counts.append([len(bank),len(query)])
  g=t.sequence(z,bank,query,seed+role)
  if not design:
   design={k:np.full((len(allocated),x.shape[1]),np.nan,'f')for k,x in g.items()}
  for k,x in g.items():design[k][query]=x
  allocated[query]+=1
 assert (allocated[np.r_[i,j]]==1).all() and allocated.sum()==len(i)+len(j)
 # Keep the same column slots in each matched walk fit, including the null.
 x=design['fake']
 m=design['near'].shape[1]//3
 v=design['far'].shape[1]//3
 assert m*3==design['near'].shape[1] and x.shape[1]==3*(m+v)
 w=x.reshape(len(allocated),3,m+v)
 fake={**design,'bio':design['moved'],'near':w[:,:,:m].reshape(len(allocated),-1),
       'far':w[:,:,m:].reshape(len(allocated),-1)}
 out={};models={}
 for prefix,styles,arms in [('',design,['chemical','marginal','one','walk','rank_drug','rank_protein']),
                             ('f_',fake,['marginal','one','walk','rank_drug','rank_protein'])]:
  for arm in arms:
   f=dest/(prefix+arm+'.txt')
   out[prefix+arm]=t.fit(z,i,j,styles,arm,seed,f)
   assert np.isfinite(out[prefix+arm]).all()
   models[f.name]=sha(f)
 save(p,**out,test=j,di=d,pi=u)
 card=dict(spec=spec,file=sha(p),models=models,features={k:digest(y[np.r_[i,j]])for k,y in design.items()},
           sizes=counts,seconds=time.time()-now)
 write(record,card)
 log('COMPLETE',tag,name,len(models),'%.1f'%card['seconds'])
 return card

def run(tag):
 global DATA,VIEW_HASH,CODE
 t.A,VIEW_HASH=views(tag,t.DR+t.PR)
 DATA=prepare(tag)
 CODE={k:sha(ROOT/k)for k in ('base20.py','trails20.py','TRAILS.md','repeat20.py','REPEATED.md')}
 tasks=[(tag,sd,c,r)for r in range(REPS)for sd in SEEDS for c in range(16)]
 with ProcessPoolExecutor(max_workers=THREADS,mp_context=mp.get_context('fork'))as pool:
  models=list(pool.map(compute,tasks))
 results={}
 m=RUN/'coexposure_a/report'/tag
 assert sha(m/'verified.json')==COEX[tag]
 assert sha(m/'forecasts.npz')==get(m/'verified.json')['files']['forecasts.npz']
 cf=array(m/'forecasts.npz')
 for sd,(z,b)in DATA.items():
  s={k:b[k]for k in ('initial','reference','midpoint','point_base')}
  f={}
  for c in range(16):
   i,j=cut(z['fold'],c)
   for r in range(REPS):
    q=array(HERE/'fits'/tag/f'{sd}_{c:02d}_{r}.npz')
    np.testing.assert_array_equal(q['test'],j)
    for k,v in q.items():
     if k in ('test','di','pi'):continue
     if k not in f:f[k]=np.full((len(z['y']),REPS),np.nan)
     f[k][j,r]=v
  assert np.isfinite(list(f.values())).all()
  anchor=b['midpoint']
  for r in range(REPS):
   s[f'instance_{r}']=anchor+.32*f['chemical'][:,r]+.45*(f['walk'][:,r]-f['one'][:,r])
  v={k:x.mean(1)for k,x in f.items()}
  s.update(v)
  np.testing.assert_array_equal(cf['fold'+str(sd)],z['fold'])
  extra=cf[str(sd)][:,list(cf['names']).index('consensus')]
  s['previous']=extra
  s['chem_aug']=anchor+.32*v['chemical']
  for pre in ('','f_'):
   r=v[pre+'rank_protein']
   w=v[pre+'rank_drug']
   comp=v[pre+'walk']-v[pre+'one']
   eta=v[pre+'walk']-v[pre+'marginal']
   s[pre+'delivered']=s['chem_aug']+.45*comp
   s[pre+'matched']=s['chem_aug']+.45*eta
   s[pre+'main']=s['chem_aug']+.45*(eta-comp)
   s[pre+'long']=anchor+.45*comp
   s[pre+'pair']=anchor+.45*eta
   s[pre+'recover']=b['reference']+.32*v['chemical']+.45*comp
   s[pre+'dual']=anchor+.24*(r+w)
   s[pre+'cooperative']=extra+.24*(r+w)
   s[pre+'balanced']=s[pre+'matched']+.26*(b['point_base']-b['reference'])+.21*r
   s[pre+'court']=s[pre+'delivered']+.2*r
  results[sd]=(z,s)
 sign_report(tag,HERE,results,'delivered',CODE,models,['chem_aug','f_delivered','previous','f_matched','one','f_walk'])
if __name__=='__main__':
 with threadpool_limits(limits=1):
  t.validate_walk()
  for tag in sys.argv[1:]:run(tag)
