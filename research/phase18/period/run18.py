"""Same conditional model and negative controls, retrained in independent time windows."""
from paths18 import *
import gc
from threadpoolctl import threadpool_limits
from types import SimpleNamespace as NS
HOME=Path(__file__).resolve().parent
sys.path[:0]=[str(HOME.parent/k)for k in ('residual','rolling')]
import update18 as roll
import curves18 as ridge
from residual import fit18 as fit
assert callable(fit.infer) and Path(fit.__file__).parent==HOME.parent/'residual'
import sign18 as op
import admit18 as admission
from competition18 import lookup,lgb
from renewal import decision18 as decision
import torch
ROOT=R/'period'
ARMS=('early','expected','swapped','frequency','full')
PLAN=sha(HOME/'PLAN.md')
CODE={f.name:sha(f)for f in [Path(__file__),*[Path(k.__file__)for k in (op,admission,ridge,roll,fit,decision)]]}
def inputs(day):
 proof={}
 for k in ('rolling_prior_','rolling_registration_','rolling_screen_','rolling_lock_','rolling_update_'+day+'_absence'):
  key=k+day if k.endswith('_')else k
  verified(key);proof[key]=sha(J/(key+'.json'))
 reg,views,known,ix,fold,n=roll.packet(day);ids,x=roll.load_features(day,'absence')
 assert np.array_equal(ids[:,:10],views[:,0])
 ref=read(roll.P/day/'issued.npz','test','challenger','reference')
 assert np.array_equal(ix[n:],ref['test']) and np.array_equal(ref['reference'],views[n:,0])
 y=lookup(reg['train_row'],reg['train_target'],reg['train_y'],ids[:n])
 return NS(day=day,q=reg,n=n,t=ids,x=x,v=views,fold=fold,known=known,y=y,groups=reg['train_group'],
    pins=proof,order=ref['challenger'],idx=ix,rows=ix[n:])
def kernels(s,e,fp):
 q=s.q;ix=s.idx
 trainyear=int(s.day[:4]);valid=e['year']<=trainyear
 history=(e['t'][valid],e['lig'][valid],e['doc'][valid],e['active'][valid].astype('f')*2.-1)
 assert np.all(s.known[history[0]])
 assert len(np.intersect1d(history[1],q['origin'][ix]))==0
 p=fp[q['origin'][ix]]
 s.veto=ridge.collisions(p,fp[np.unique(history[1])]).any(1)
 query=torch.as_tensor(p,device='cuda')
 ref=torch.as_tensor(np.array(fp),device='cuda')
 early=np.zeros((*s.t.shape,11),'f')
 state=ridge.regress('early',history,ref,query,s.t,None,early,-2)
 early[s.veto]=0
 del ref
 ref=torch.as_tensor(fp[q['origin'][q['representatives']]],device='cuda')
 new=np.zeros_like(early);checks=[]
 for f in [0,1,2,3,4,5,6,-1]:
  allow=(q['assignment'][q['reference']]!=f)&(q['labels']!=0)
  loc=np.flatnonzero(s.fold==f)
  if f!=-1:assert not np.intersect1d(q['train_group'][loc],q['block'][q['assignment']!=f]).size
  else:assert not ridge.collisions(p[loc],ref.cpu().numpy()).any()
  z=tuple(q[k][allow]for k in ('targets','reference','study','labels'))
  dst=np.zeros((len(loc),18,11),'f')
  checks.append(ridge.regress('recent',z,ref,query[torch.as_tensor(loc,device='cuda')],s.t[loc],None,dst,f))
  new[loc]=dst
 s.past=early.astype('f2').astype('f');s.new=new.astype('f2').astype('f')
 assert np.isfinite(s.past).all()and np.isfinite(s.new).all()
 return dict(basis=ridge.BANK,clock=ridge.ASSAY,guard=ridge.GUARD,prints=ridge.lb.FIVE,checks=checks,early=state,
    veto_train=s.veto[:s.n].sum(),veto_test=s.veto[s.n:].sum(),versions=[str(torch.__version__),lgb.__version__],
    prior=int(valid.sum()),historical=int(len(np.unique(history[0]))),cutoff=trainyear,
    recent=len(np.unique(q['targets'])),train=s.n,eligible=len(ix)-s.n,
    early_sha=hashlib.sha256(s.past.tobytes()).hexdigest(),recent_sha=hashlib.sha256(s.new.tobytes()).hexdigest())
def features(s,mode,j):
 a=s.past[j]
 if mode in ('expected','swapped'):
  a=a.copy()
  if mode=='swapped':a[:,:,7:9]=a[:,:,9:11]
  else:a[:,:,7]-=a[:,:,8];a[:,:,8]=0
  mode='early'
 return op.features(mode,decision,s.known,s.v[j],s.t[j],s.x[j],a,s.new[j])
def run_model(s,arm):
 # Same architecture, training weights and seeds as residual/fit18.py.
 tag='period_fit_'+s.day+'_'+arm
 path=lambda h,k:ROOT/s.day/(arm+'_'+h+'_'+str(k)+'.txt')
 if (J/(tag+'.json')).exists():
  cfg=verified(tag);assert cfg['code']==CODE and cfg['pins']==s.pins
 else:
  z,names=features(s,arm,slice(None,s.n))
  active=s.y==1;freq=active.sum(1);observed=s.y!=0
  g=np.unique(s.groups,return_inverse=True)[1].ravel()
  base=1/np.maximum(1,np.bincount(g)[g]/120.)**.35
  stats=[];files=[];start=time.time()
  for kind in op.HEADS:
   mask=(observed if kind=='response'else np.ones_like(active))&~s.veto[:s.n,None]
   target=(s.y<0 if kind=='weak'else active)[mask]
   weight=base/np.maximum(freq,1)**(.45 if kind=='active'else .15)
   w=np.broadcast_to(weight[:,None],mask.shape)[mask];w/=w.mean()
   x=z[mask];data=lgb.Dataset(x,label=target.astype('i1'),weight=w,feature_name=list(names))
   config=dict(objective='binary',num_threads=2,learning_rate=.052,verbosity=-1,
     num_leaves=12 if kind=='response'else 20,min_data_in_leaf=90 if kind=='response'else 135,max_bin=127,
     max_depth=6,feature_fraction=.78,bagging_fraction=.82,bagging_freq=2,deterministic=True,force_col_wise=True,
     lambda_l2=16.,lambda_l1=.35,metric='binary_logloss',data_random_seed=1771)
   for seed in op.SEEDS:
    model=lgb.train(dict(config,seed=seed),data,num_boost_round=91 if kind=='response'else 137)
    p=path(kind,seed);u=tmp(p);model.save_model(str(u));again=lgb.Booster(model_file=str(u))
    np.testing.assert_allclose(model.predict(x[:165],num_threads=2),again.predict(x[:165],num_threads=2),atol=1.e-13,rtol=0)
    u.replace(p);files.append(p)
    del model,again
   stats.append(dict(head=kind,labels=len(x),yes=target.sum()));del data,x;gc.collect()
  del z
  done(tag,files,schema=list(names),counts=stats,pins=s.pins,code=CODE,plan=PLAN,seconds=time.time()-start)
  cfg=verified(tag)
 models={h:[lgb.Booster(model_file=str(path(h,k)))for k in op.SEEDS]for h in op.HEADS}
 out={h:[]for h in op.HEADS}
 for i in range(s.n,len(s.t),1600):
  x,cols=features(s,arm,slice(i,i+1600));assert list(cols)==cfg['schema']
  for h,m in models.items():out[h].append(fit.infer(x,m))
  del x
 return {h:np.vstack(v)for h,v in out.items()},sha(J/(tag+'.json'))
def issue(s,meta):
 j=slice(s.n,None)
 models=[lgb.Booster(model_file=str(roll.location(s.day,'absence','record',k)))for k in decision.SEEDS]
 x,names=features(s,'exposure',j);assert list(names)==models[0].feature_name()
 rec=fit.infer(x,models);del x,models
 data=dict(test=s.rows,reference=s.order,veto=s.veto[j],targets=s.t[j])
 scores={};pins={}
 for arm in ARMS:
  out,pins[arm]=run_model(s,arm)
  scores[arm]=out['response'].astype('f')
  item=admission.choices(s.order,s.known,s.t[j],s.veto[j],rec,**out)
  for k in ('conditional','admit_moderate','rank_active'):
   data[arm+'__'+k]=item[k]
  del out;gc.collect()
 f=ROOT/s.day/'issued.npz';g=ROOT/s.day/'conditional.npz'
 ridge.pack(f,**data);ridge.pack(g,**scores)
 done('period_issued_'+s.day,[f,g],day=s.day,pins=s.pins,models=pins,code=CODE,plan=PLAN,meta=meta)
def main():
 assert LOCAL and SCOPE=='publication' and __debug__
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.set_num_threads(2);torch.set_grad_enabled(False);torch.cuda.set_per_process_memory_fraction(.55)
 _,e=ridge.history();p=D/'prints.npy'
 assert sha(p)==ridge.lb.FIVE
 fp=np.load(p,mmap_mode='r')
 for day in roll.WINDOWS[1:]:
  start=time.time();tag='period_issued_'+day
  if (J/(tag+'.json')).exists():
   rec=verified(tag);assert rec['code']==CODE and rec['plan']==PLAN
   continue
  s=inputs(day);stamp('basis',day,s.n,s.t.shape)
  audit=kernels(s,e,fp);stamp('historical',day,audit['early'],audit['veto_test'])
  torch.cuda.empty_cache()
  issue(s,audit)
  del s;gc.collect();stamp('complete',day,round(time.time()-start,2))
if __name__=='__main__':
 with threadpool_limits(2):main()
