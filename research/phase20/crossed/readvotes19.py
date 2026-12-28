"""Cross-fitted estimators for partner-conditional weighted votes. No official test."""
from reference19 import *
from votes19 import BASE,CHEM,threads
import time,argparse,sys
from threadpoolctl import threadpool_limits
INTER='votes_trees01'
def load_cell(z,tag,seed,index,pilot=False):
 f=BASE/('pilot'if pilot else 'features')/(tag+'_'+str(seed))/f'cell{index:02d}.npz'
 rec=get(f.with_suffix('.json'));a=array(f)
 assert rec['tag']==tag and rec['seed']==seed and rec['cell']==index
 assert rec['hash']==sha(f)and rec['molecular']==CHEM[tag]
 assert all((ROOT/p).name==p and sha(ROOT/p)==h for p,h in rec['code'].items())
 assert np.isfinite(a['values']).all()and np.isfinite(a['base']).all()
 r=a['rows'][a['fold']<9];q=a['rows'][a['fold']==9]
 assert np.array_equal(a['rows'],np.r_[r,q])
 assert np.array_equal(q,np.flatnonzero(z['fold']==index))
 assert np.array_equal(r,np.flatnonzero((z['fold']//4!=index//4)&(z['fold']%4!=index%4)))
 assert a['values'].shape==(len(r)+len(q),651)and a['base'].shape[1]==39
 assert len(set(a['columns']))==651
 return a,r,q,rec['hash']
def views(a):
 x=a['values']
 d=x[:,:35].reshape(len(x),5,7)
 p=x[:,35:91].reshape(len(x),8,7)
 t=x[:,91:].reshape(len(x),8,5,14)
 assert a['columns'][91]=='fp+esm.y'and a['columns'][371]=='fp+null_esm.y'
 return d,p,t
def axes(a):
 # Ligand-only/unary views use partner marginal frequencies as a training weight.
 # These are deliberately not chemistry-only training controls.
 d,p,t=views(a)
 flat=lambda *vs:np.column_stack([v.reshape(len(v),-1)for v in vs])
 return dict(ligand=flat(d),protein=flat(p[:,:4]),additive=flat(d,p[:,:4]),
   no_transformer=flat(d[:,:2],p[:,:4],t[:,:4,:2]),
   reassigned=flat(d,p[:,4:],t[:,4:]),paired=flat(d,p[:,:4],t[:,:4]),
   historical=a['base'],expanded=flat(d,p[:,:4],t[:,:4],a['base']))
def centre(x,n):
 mu=x[:n].mean(0,dtype='f8');sd=x[:n].std(0,dtype='f8').clip(1.e-6)
 t=((x-mu)/sd).clip(-5,5).astype('f')
 assert np.isfinite(t).all()
 return t,mu,sd
def ridge(t,y):
 a=t[:len(y)].astype(float);b=y-y.mean()
 h=a.T@a;z=a.T@b
 v=np.linalg.solve(h+np.eye(h.shape[0])*(.32*len(y)),z)
 return (t[len(y):]@v)*4,v*4
def gradient(t,y,seed):
 if 'PBS_JOBID'not in os.environ:sys.path.insert(0,str(X.parent/'phase15_promotion_2026-12-20/private-lib'))
 import lightgbm as lg
 opts=dict(objective='binary',metric='None',verbosity=-1,num_threads=threads,learning_rate=.046,
   min_data_in_leaf=66,lambda_l2=9,num_leaves=10,feature_fraction=.44,bagging_fraction=.8,
   bagging_freq=1,max_bin=63,seed=seed,deterministic=True,force_col_wise=True,feature_pre_filter=False)
 fit=lg.train(opts,lg.Dataset(t[:len(y)],label=y),num_boost_round=104)
 return [fit.predict(t[len(y):],raw_score=True,num_iteration=k,num_threads=threads)for k in (40,104)],fit.model_to_string()
def read(a,r,z,seed,check):
 output={};state={};n=len(r);y=z['y'][r].astype(float)
 for feature,x in axes(a).items():
  t,m,s=centre(x,n);rr,v=ridge(t,y);(short,full),model=gradient(t,y,seed)
  output[feature+'_ridge']=rr;output[feature+'_early']=short;output[feature+'_boost']=full
  output[feature]=.5*rr+.25*(short+full)
  for key,val in zip(['mu','sd','coef','model'],[m,s,v,model]):state[feature+'_'+key]=val
  if check:
   j=np.arange(0,len(rr),max(1,len(rr)//4))
   np.testing.assert_allclose(rr[j],(((x[n+j]-m)/s).clip(-5,5)@v),atol=3e-6)
   import lightgbm as lg
   np.testing.assert_allclose(lg.Booster(model_str=model).predict(t[n+j],num_threads=threads,raw_score=True),full[j],atol=1e-6)
 return output,state
def run(cfg,fit=read,folder=INTER,files=()):
 k=cfg.slot-1;tag=TAGS[k//6];seed=SEEDS[k%6];ident=tag+'_'+str(seed)
 z=pack(tag,seed)
 folder=Path('crossed')/(folder+('_localtest'if cfg.pilot else ''))/ident
 start=time.perf_counter()
 signature={f:sha(ROOT/f)for f in ['readvotes19.py','reference19.py','votes19.py',*files]}
 with threadpool_limits(limits=threads,user_api='blas'):
  for j in range(16):
   if cfg.pilot and j>0:break
   f=X/'results'/folder/f'cell{j:02d}.npz';w=X/'models'/folder/f.name;rfile=f.with_suffix('.json')
   if rfile.exists():
    rec=get(rfile)
    assert rec['signature']==signature and rec['sha']==sha(f)and rec['weights']==sha(w)
    continue
   a,r,q,proof=load_cell(z,tag,seed,j,cfg.pilot)
   output,state=fit(a,r,z,seed+1217*j,j==0)
   m=np.column_stack(list(output.values()))
   assert m.shape[0]==len(q)and np.isfinite(m).all()
   for key,axis in [('ligand','drug'),('protein','t')]:
    if key in output:
     _,i,h=np.unique(z[axis][q],return_index=True,return_inverse=True)
     np.testing.assert_allclose(output[key],output[key][i[h.ravel()]],atol=1e-6)
   save(w,**state)
   save(f,indices=q,logits=m,names=list(output),primary=z['primary'][q],static=z['static'][q])
   info=dict(tag=tag,seed=seed,cell=j,train=len(r),test=len(q),job=os.getenv('PBS_JOBID'),release=os.getenv('REL'),
    signature=signature,source=proof,sha=sha(f),weights=sha(w),elapsed=time.perf_counter()-start)
   t=rfile.with_suffix('.partial');t.write_text(json.dumps(info,indent=1)+'\n');t.replace(rfile)
   print(tag,seed,j,len(r),len(q),round(info['elapsed'],2),flush=True)
   if cfg.pilot:print('models',list(output),'packed',w.stat().st_size)
def parse():
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,default=int(os.getenv('SLOT',1)));p.add_argument('--pilot',action='store_true')
 return p.parse_args()
if __name__=='__main__':run(parse())
