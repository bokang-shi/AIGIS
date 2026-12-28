"""Learn how much a historical preference reversal matters for a new query pair."""
from base20 import *
import multiprocessing as mp
import torch
from torch import nn
import torch.nn.functional as F
import preference_set20 as p
from examples20 import pairs

NAME='preferences_a'
HERE=RUN/NAME
STORE=Path(os.environ['XX'])/'models/crossed'/NAME
PINS={'bindingdb':'84baf9ae625c830a783df7e4aa5269c7b2022190e9d333e98875e3356cf6a887',
      'biosnap':'56c5ef3f73be79d5d317ad556263b37b72680d60cb667bafdc5ce0094cbf6950'}
STARTS=[58913,81031]
EPOCHS=21
BRANCHES=(*p.FORMATS,'random','uniform','weighted')
class Direction(nn.Module):
 def __init__(self,size,other):
  super().__init__()
  self.width=other
  self.context=nn.Sequential(nn.Linear(size+2*other,40),nn.SiLU(),nn.Linear(40,28),nn.SiLU())
  self.select=nn.Linear(28,5)
  self.weight=nn.Linear(28,5*other)
  self.witness=nn.Linear(5,1,bias=False)
 def forward(self,x):
  diff=x[:,:,-self.width:]
  h=self.context(torch.cat([x[:,:,:-self.width],diff.abs()],2))
  attention=self.select(h).softmax(1)
  direction=self.weight(h).view(len(x),p.WIDTH,5,self.width)
  votes=4.*torch.tanh(.25*(diff.unsqueeze(2)*direction).sum(3))
  return self.witness((votes*attention).sum(1)).flatten()

class Contrast(nn.Module):
 def __init__(self):
  super().__init__()
  self.drug=Direction(p.DF,p.PF)
  self.receptor=Direction(p.PF,p.DF)
 def forward(self,x,z):
  d=self.drug(x);r=self.receptor(z)
  return torch.stack([d+r,d,r],dim=1)
def report(model,x):
 model.eval()
 with torch.no_grad():
  return torch.cat([model(u,v)for u,v in zip(x[0].split(384),x[1].split(384),strict=True)]).numpy()
def train(task,role,x,label,contrast,seed,path):
 t=time.time()
 torch.manual_seed(seed);rng=np.random.default_rng(seed)
 y=torch.from_numpy(label);n=len(y)
 model=Contrast()
 opt=torch.optim.AdamW(model.parameters(),lr=.0031,weight_decay=.017)
 schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00019)
 history=[]
 for epoch in range(EPOCHS):
  loss=0.
  for take in np.array_split(rng.permutation(n),max(1,n//320)):
   groups=[];d=len(take)
   if role!='uniform':
    groups=[pool[rng.integers(0,len(pool),42)]for pool in contrast if len(pool)]
   if groups:
    extra=np.concatenate(groups)
    ix,back=np.unique(np.r_[take,extra.ravel()],return_inverse=True)
    pred=model(x[0][ix],x[1][ix])[back.ravel()]
   else:pred=model(x[0][take],x[1][take])
   base=F.binary_cross_entropy_with_logits(pred[:d,0],y[take])
   marginal=F.binary_cross_entropy_with_logits(pred[:d,1:],y[take,None].expand(-1,2))
   err=base+.22*marginal
   if groups:
    paired=pred[d:,0].reshape(-1,2)
    err=err+(.90 if role=='weighted'else .38)*F.softplus(paired[:,1]-paired[:,0]).mean()
   opt.zero_grad(set_to_none=True);err.backward()
   nn.utils.clip_grad_norm_(model.parameters(),2.)
   opt.step();loss+=float(err.detach())*d
  history.append(loss/n);schedule.step()
 test=tuple(v[n:]for v in x)
 pred=report(model,test)
 sample=tuple(v[:13].clone()for v in test)
 sample[0][:,:,-p.PF:]*=-1.;sample[1][:,:,-p.DF:]*=-1.
 np.testing.assert_allclose(report(model,sample),-pred[:len(sample[0])],atol=2.e-6)
 np.testing.assert_allclose(pred[:,0],pred[:,1]+pred[:,2],atol=2.e-6)
 assert np.isfinite(pred).all()
 stage=path.with_suffix('.part')
 torch.save(dict(role=role,task=task,seed=seed,weights=model.state_dict(),history=history),stage)
 stage.replace(path)
 twin=Contrast()
 twin.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['weights'])
 np.testing.assert_allclose(pred[:13],report(twin,tuple(v[:13].flip(1)for v in test)),rtol=2.e-5,atol=1.e-5)
 return pred,dict(hash=sha(path),seconds=time.time()-t,loss=history[-1])

def compute(task):
 tag,sd,c=task
 key=f'{sd}_{c:02d}';tic=time.time()
 base=HERE/'fits'/tag;base.mkdir(parents=True,exist_ok=True)
 path=STORE/tag/key;path.mkdir(parents=True,exist_ok=True)
 out=base/(key+'.npz');note=out.with_suffix('.json')
 z,_=DATA[sd];i,j=cut(z['fold'],c);disjoint(z,i,j)
 cfg=dict(tag=tag,seed=sd,cell=c,train=digest(i),held=digest(j),labels=digest(z['y'][i]),program=CODE,
          starts=STARTS,axes=VIEW_HASH,version=str(torch.__version__))
 if note.exists():
  card=get(note)
  assert card['config']==cfg and card['forecast']==sha(out)
  for k,r in card['runs'].items():assert sha(path/k)==r['hash']
  return card
 fields,episodes=p.design(A,z,i,j,c,sd)
 tensor={k:tuple(torch.from_numpy(v)for v in values)for k,values in fields.items()}
 log('JOINED',tag,key,len(i),len(j),round(time.time()-tic,1))
 label=z['y'][i].astype('f')
 contrasts=[pairs(z[k][i],label)for k in ('drug','t')]
 assert all(len(v)for v in contrasts)
 values={};runs={}
 for start in STARTS:
  seed=int((start*3109+sd*211+c*3877)%2147483646+1)
  for k in BRANCHES:
   leaf=f'{k}_{start}.pt';q=path/leaf;rc=q.with_suffix('.json');score=q.with_suffix('.npy')
   if rc.exists():
    card=get(rc)
    assert card['config']==cfg and card['meta']['hash']==sha(q)and card['test']==sha(score)
    pred=np.load(score,allow_pickle=False);meta=card['meta']
   else:
    x=tensor[k if k in tensor else 'aligned']
    pred,meta=train(cfg,k,x,label,contrasts,seed,q)
    np.save(score,pred,allow_pickle=False)
    write(rc,dict(config=cfg,meta=meta,test=sha(score)))
   values[k]=values.get(k,0.)+pred/len(STARTS)
   runs[leaf]=meta
   if c==0:log('PREDICT',tag,key,leaf,round(meta['seconds'],1))
 save(out,**values,train=i,held=j)
 record=dict(config=cfg,forecast=sha(out),episodes=episodes,runs=runs,runtime=time.time()-tic)
 write(note,record)
 log('FINISHED',tag,key,len(runs),round(time.time()-tic,1))
 return record
def assemble(tag,ledger):
 d=RUN/'examples_a/report'/tag;stamp=d/'verified.json'
 assert sha(stamp)==PINS[tag]and sha(d/'forecasts.npz')==get(stamp)['files']['forecasts.npz']
 old=array(d/'forecasts.npz');res={}
 for sd,(z,b)in DATA.items():
  np.testing.assert_array_equal(z['fold'],old['fold'+str(sd)])
  existing=dict(zip(old['names'].tolist(),old[str(sd)].T,strict=True))
  val={k:np.full((len(z['y']),3),np.nan,'f')for k in BRANCHES}
  for c in range(16):
   i,j=cut(z['fold'],c)
   rec=array(HERE/'fits'/tag/f'{sd}_{c:02d}.npz')
   np.testing.assert_array_equal(rec['held'],j);np.testing.assert_array_equal(rec['train'],i)
   for k in BRANCHES:
    assert np.isnan(val[k][j]).all()
    val[k][j]=rec[k]
  m={k:existing[k]for k in ('midpoint','reference','point_base','aligned_independent','aligned_both_conditional','aligned_increment','joint_plus')}
  np.testing.assert_allclose(m['midpoint'],b['midpoint'],atol=1.e-7)
  pred=m['aligned_independent']
  for k,f in val.items():
   assert np.isfinite(f).all()
   m[k]=f[:,0];m[k+'_plus']=pred+.34*f[:,0]
   m[k+'_conditional']=m['aligned_both_conditional']+.34*f[:,0]
  m['drug_anchor']=pred+.34*val['aligned'][:,1]
  m['protein_anchor']=pred+.34*val['aligned'][:,2]
  m['joint_contrasts']=m['aligned_increment']+.34*val['aligned'][:,0]
  m['anchor_compromise']=pred+.34*(val['aligned'][:,0]-.5*val['reassigned'][:,0])
  m['anchor_agreement']=pred+.34*(val['uniform'][:,0]+val['weighted'][:,0]+val['aligned'][:,0])/3.
  m['real_contrasts']=pred+.34*(val['aligned'][:,0]-val['random'][:,0])
  res[sd]=(z,m)
 sign_report(tag,HERE,res,'aligned_plus',dict(source=CODE,parent=PINS[tag]),ledger,
  ['aligned_independent','aligned_both_conditional','aligned_increment','reassigned','random','sequence','placebo',
   'reassigned_plus','random_plus','sequence_plus','placebo_plus'])
def run(tag):
 global DATA,A,VIEW_HASH,CODE
 A,VIEW_HASH=views(tag,p.DCH+p.PCH)
 DATA=prepare(tag)
 CODE={k:sha(ROOT/k)for k in ('base20.py','examples20.py','preferences20.py','preference_set20.py','PREFERENCES.md','score20.py')}
 tasks=[(tag,int(sd),c)for sd in SEEDS for c in range(16)]
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 with ProcessPoolExecutor(max_workers=THREADS,mp_context=mp.get_context('fork'))as pool:
  ledger=list(pool.map(compute,tasks))
 assemble(tag,ledger)
if __name__=='__main__':
 with threadpool_limits(1):run(sys.argv[1])
