"""Cross-fitted measurement-history propensity on the reviewed human donor universe.

A zero label means 'no measurement in this specific training mask'. No probability
of biological inactivity, efficacy or binding is assigned from absent records.
Cross-validation groups identical sequences. No chemical query or evaluation
labels are loaded here. All calibration outputs are indexed by reviewed row.
"""
from core import *
import torch,time,gc,argparse,math
from torch import nn
from torch.nn import functional as nnf
from scipy.stats import rankdata
F=Z/'full';D=F/'phase17/deploy';P=F/'phase17/presence';P.mkdir(exist_ok=True)
U=Z.parent/'structure'
FITS=('common','bdb','prot0','family1')
CHANNELS=('sequence','geometry','regions','random_regions','dated','annotations','network','coverage','shuffled')
SEEDS=(7523,19229)
K=5
STEPS=36
def norm(x,valid=None):
 selected=x if valid is None else x[valid]
 mu=selected.mean(0);sd=selected.std(0,unbiased=False).clamp_min(1.e-5)
 out=((x-mu)/sd).clamp(-5.,5.)
 if valid is not None:out[~valid]=0.
 if not torch.isfinite(out).all():raise ValueError('Invalid representation')
 return out
def load_feature(name,axis,dev):
 n=len(axis['acc'])
 def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=dev)
 if name=='sequence':
  z=np.load(F/'esm.npy',mmap_mode='r')
  parts=[]
  for k in range(3):
   b=tensor(np.ascontiguousarray(z[:,k]));parts.append(norm(b))
  x=.25*parts[0]+.4*parts[1]+.35*parts[2]
  return norm(x)
 if name in ('regions','random_regions'):
  m=read(F/'esm_cavity.npz','mask','axis_sha256')
  assert str(m['axis_sha256'])==str(axis['axis_sha256'])
  p='esm_cavity.npy'if name=='regions'else'esm_cavity_control.npy'
  z=np.load(F/p,mmap_mode='r')
  agg=torch.empty((n,z.shape[2]),device=dev)
  counts=tensor(m['mask'].sum(1)).clamp_min(1)
  for j in range(0,n,1024):
   block=slice(j,j+1024)
   a=tensor(z[block].copy())
   agg[block]=a.sum(1)/counts[block,None]
  return norm(agg,torch.as_tensor(m['mask'].any(1),device=dev))
 if name=='geometry':
  z=read(U/'shape.npz','mask','acc','features')
  np.testing.assert_array_equal(z['acc'],axis['acc'])
  return norm(tensor(z['features']),torch.as_tensor(z['mask'],device=dev))
 lookup={'annotations':['pfam','interpro','ontology_mf','ontology_bp','ontology_cc','reactome','complex'],
         'network':['physical','biogrid','biogrid_low','string_coexpression','string_experimental'],
         'dated':['pfam','interpro','before24_bp','before24_mf','before24_cc']}
 with np.load(F/'embeddings.npz',allow_pickle=False)as y:
  np.testing.assert_array_equal(y['acc'],axis['acc'])
  quality=y['quality'];labels=list(y['names'])
  if name=='coverage':
   value=quality[:,:,2:].reshape(n,-1)
   return norm(tensor(np.column_stack([value,np.log1p(axis['length'])])))
  keys=lookup['annotations'if name=='shuffled'else name]
  parts=[]
  for k in keys:
   i=labels.index(k)
   z=norm(tensor(y[k]),torch.as_tensor(quality[:,i,1]>0,device=dev))
   parts.append(z)
   if name=='dated':parts.append(norm(tensor(quality[:,i,2:])))
  return torch.column_stack(parts)
def sequence_folds(seq_sha):
 return np.asarray([int(str(h)[:16],16)%K for h in seq_sha],'i4')
def forward(x):
 # A separate logistic residual can represent rare annotation effects without
 # demanding that every such effect pass through the hidden layer.
 class Propensity(nn.Module):
  def __init__(self,d):
   super().__init__()
   self.lr=nn.Linear(d,1)
   self.nonlin=nn.Sequential(nn.Linear(d,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.35),nn.Linear(64,1))
  def forward(self,x):
   return (self.lr(x)+self.nonlin(x)).ravel()
 return Propensity(x.shape[1]).to(x.device)
def fit(x,train,labels,seed):
 torch.manual_seed(seed)
 z=x[train];y=labels[train]
 model=forward(z);model.train()
 opt=torch.optim.AdamW(model.parameters(),lr=.0055,weight_decay=.15)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0055,total_steps=STEPS,pct_start=.19,div_factor=8.,final_div_factor=12.)
 weight=((len(y)-y.sum())/y.sum()).sqrt()
 for j in range(STEPS):
  opt.zero_grad(set_to_none=True)
  noisy=nnf.dropout(z,p=.22,training=True)
  pred=model(noisy)
  loss=nnf.binary_cross_entropy_with_logits(pred,y,pos_weight=weight)
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
  opt.step();sched.step()
 if not torch.isfinite(loss):raise ValueError('Non-finite exposure loss')
 return model.eval(),loss.item()
def metrics(y,z):
 pos=y.astype(bool);p=int(pos.sum());n=int((~pos).sum())
 order=np.argsort(-z,kind='stable')
 hit=pos[order];cut=len(hit)//10
 return dict(n=len(y),donors=p,roc_auc=float((rankdata(z)[pos].sum()-p*(p+1)/2)/(p*n)),
    average_precision=float((np.cumsum(hit)/np.arange(1,len(hit)+1))[hit].mean()),
    donor_recall_best_decile=float(hit[:cut].sum()/p))
def unit(z):
 s=z.astype('f')
 return np.clip((s-s.mean())/s.std().clip(1.e-6),-4.,4.)
def channels(axis,folds,dev,fit_names):
 # The model for a training mask has its own optimizer, random draws, held-out
 # exposure labels and checkpoints. Distinct masks never share trained parameters.
 state={}
 for name in fit_names:
  b=read(D/(name+'.npz'),'group','axis_sha256')
  assert str(b['axis_sha256'])==str(axis['axis_sha256'])
  prefix=P/name;prefix.mkdir(exist_ok=True)
  state[name]=(prefix,b['group']==2)
 checks=[W/'presence18.py',F/'axis.npz',F/'embeddings.npz',F/'esm.npy',F/'esm_cavity.npy',F/'esm_cavity_control.npy',F/'esm_cavity.npz',U/'shape.npz']
 version=digest(json.dumps(files(checks),sort_keys=True))
 for i,key in enumerate(CHANNELS):
  t0=time.perf_counter();x=load_feature(key,axis,dev)
  for name,(base,y)in state.items():
   dest=base/(key+'.npz');receipt=dest.with_suffix('.json')
   if receipt.is_file():
    info=json.loads(receipt.read_bytes())
    assert info['version']==version and info['sha256']==sha(dest) and info['donors_sha256']==hashlib.sha256(y.tobytes()).hexdigest()
    continue
   labels=y if key!='shuffled' else np.random.default_rng(125901).permutation(y)
   ys=torch.as_tensor(labels,dtype=torch.float32,device=dev)
   score=np.full((len(SEEDS),len(y)),np.nan,'f');losses=[]
   w={}
   for f in range(K):
    train=torch.as_tensor(folds!=f,device=dev)
    assert np.intersect1d(axis['seq_group'][folds==f],axis['seq_group'][folds!=f]).size==0
    for j,seed in enumerate(SEEDS):
     model,loss=fit(x,train,ys,seed+f*181)
     with torch.no_grad():
      pred=model(x[~train]).cpu().numpy()
     score[j,folds==f]=pred;losses.append(loss)
     for param,v in model.state_dict().items():w[f'fold{f}_seed{j}_'+param]=v.detach().cpu().numpy()
     del model
   assert np.isfinite(score).all()
   npz(dest,logits=score,fold=folds,losses=losses,n_steps=STEPS,seeds=SEEDS,**w)
   rep=metrics(y,score.mean(0))
   print(name,key,'AUROC',round(rep['roc_auc'],4),'AP',round(rep['average_precision'],4),'seconds',round(time.perf_counter()-t0,1),flush=True)
   dump(receipt,dict(version=version,sha256=sha(dest),donors_sha256=hashlib.sha256(y.tobytes()).hexdigest(),metrics=rep))
   del w
  del x;gc.collect()
 for name,(base,y)in state.items():
  rows=[];z={};inputs=[]
  for key in CHANNELS:
   path=base/(key+'.npz');score=read(path,'logits')['logits']
   z[key]=unit(score.mean(0));inputs.extend((path,path.with_suffix('.json')))
  z['intrinsic']=unit(.5*z['sequence']+.25*z['geometry']+.25*z['regions'])
  z['early']=unit(.55*z['intrinsic']+.45*z['dated'])
  z['full']=unit(.35*z['intrinsic']+.30*z['annotations']+.20*z['network']+.15*z['coverage'])
  for key,q in z.items():rows.append(dict(fit=name,view=key,**metrics(y,q)))
  path=P/(name+'.npz');summary=P/(name+'.tsv')
  npz(path,**z,axis_sha256=axis['axis_sha256'],fit_sha256=sha(D/(name+'.npz')),fold=folds)
  table(summary,rows)
  final('full/phase17/presence/'+name,[W/'presence18.py'],[*checks[1:],D/(name+'.npz'),*inputs],[path,summary],
    folds=K,grouping='SHA256 of full canonical sequence. Identical sequences grouped.',seeds=SEEDS,device=dev,torch=str(torch.__version__),
    interpretation='Exposure labels denote a measured training target. Unexposed proteins are not treated as inactive. All ranks are out of fold within the observed training mask.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('fits',nargs='+',choices=FITS)
 args=p.parse_args();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 torch.cuda.set_per_process_memory_fraction(min(.95,2.3*2**30/torch.cuda.get_device_properties(0).total_memory))
 a=read(F/'axis.npz');f=sequence_folds(a['seq_sha256'])
 channels(a,f,'cuda',args.fits)

