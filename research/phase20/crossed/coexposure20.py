"""Couple evidence for reported pairings and conditional preferences, under double exclusion."""
from base20 import *
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
import math
NAME=os.environ.get('PAIR_ID','coexposure_a')
HERE=RUN/NAME
STORE=Path(os.environ['XX'])/'models/crossed'/NAME
DRUG=('drug_fp','drug_graph','drug_graph0','drug_graph2','drug_middle','drug_end','drug_raw')
TARGET=('prot_esm','prot_protbert','prot_local','prot_pattern','bio_domain','bio_pathway','bio_molecular','bio_cavity','bio_physical')
ARMS=('both','direct','preference','exposure','rewired','null','ligand')
STARTS=(31231,96503)
ANCHORS=112
DIM=32

def represent(terms,ref,anchor,perm=None):
 # All statistics are functions of the training identities alone.
 out=None
 for k in terms:
  x=np.asarray(A[k][:,anchor],dtype='f')
  train=x[ref]
  x=((x-train.mean(0))/np.maximum(train.std(0),.001)).clip(-5.,5.)
  if perm is not None:x=x[perm]
  out=x if out is None else out+x
 return out/len(terms)
def inputs(tag,z,i,j,seed):
 rng=np.random.default_rng(seed)
 dm=np.unique(z['drug'][i]);pt=np.unique(z['t'][i])
 m=rng.choice(dm,size=ANCHORS,replace=len(dm)<ANCHORS)
 p=rng.choice(pt,size=ANCHORS,replace=len(pt)<ANCHORS)
 x=np.stack([represent(sub,dm,m)for sub in [DRUG[:1],DRUG[1:4],DRUG[4:]]],1)
 v=np.stack([represent(sub,pt,p)for sub in [TARGET[:2],TARGET[2:4],TARGET[4:]]],1)
 # Break the correspondence only for the third protein channel among
 # similarly covered TRAINING receptors. Runtime query features stay fixed.
 u=v.copy();linked=np.asarray(A['linked']).astype(bool).reshape(-1)
 obs=pt[linked[pt]];obs=obs[np.argsort(A['meta'][obs,1],kind='stable')]
 moved=np.arange(len(u))
 for ids in np.array_split(obs,max(1,len(obs)//22)):
  order=rng.permutation(ids);moved[order]=np.roll(order,1)
 u[:,2]=v[moved,2]
 assert np.array_equal(u[z['t'][j]],v[z['t'][j]])
 assert np.isfinite(x).all()and np.isfinite(v).all()
 return torch.from_numpy(x),torch.from_numpy(v),torch.from_numpy(u),dict(drug_anchor=m,protein_anchor=p,donors=moved)

class Assembly(nn.Module):
 def __init__(self,n=ANCHORS,h=DIM):
  super().__init__()
  self.xw=nn.Parameter(torch.randn(3,n,h)/math.sqrt(n))
  self.yw=nn.Parameter(torch.randn(3,n,h)/math.sqrt(n))
  self.view_x=nn.Linear(3*h,3);self.view_y=nn.Linear(3*h,3)
  self.x=nn.Sequential(nn.Linear(3*h,h),nn.SiLU(),nn.Dropout(.23),nn.Linear(h,2))
  self.y=nn.Sequential(nn.Linear(3*h,h),nn.SiLU(),nn.Dropout(.23),nn.Linear(h,2))
  self.head=nn.Sequential(nn.Linear(9*h,48),nn.SiLU(),nn.Dropout(.31),nn.Linear(48,2))
  self.d=nn.Dropout(.18)
 def encode(self,d,p):
  def project(x,w):
   return F.silu(torch.bmm(self.d(x).transpose(0,1),w).transpose(0,1))
  a=project(d,self.xw);b=project(p,self.yw)
  q=a.flatten(1);r=b.flatten(1)
  return a*(.25+2.25*F.softmax(self.view_x(q),1))[:,:,None],b*(.25+2.25*F.softmax(self.view_y(r),1))[:,:,None],self.x(q),self.y(r)
 def combine(self,data):
  a,b,u,v=data
  pairs=(a[:,:,None]*b[:,None,:]).flatten(1)
  w=self.head(pairs)
  # The second term is a query-dependent interaction. Reporting propensity
  # can modulate its scale, but has its own objective.
  interaction=w[:,0]*(.65+.70*torch.sigmoid(w[:,1]))
  dose=u[:,0]+v[:,0]+interaction
  return torch.stack([dose,u[:,0],v[:,0],interaction,w[:,1],u[:,0]+v[:,0],u[:,1],v[:,1]],1)
 def forward(self,d,p):return self.combine(self.encode(d,p))

def known_contrasts(key,label):
 good=np.flatnonzero(label==1);bad=np.flatnonzero(label==0)
 k=np.intersect1d(key[good],key[bad])
 if len(k):
  return [(np.flatnonzero((key==r)&(label==1)),np.flatnonzero((key==r)&(label==0))) for r in k]
 return []
def contrast(pair,rng,n):
 if not pair:return np.empty((0,2),dtype='i8')
 ix=rng.integers(0,len(pair),size=n)
 u=rng.random((len(ix),2))
 return np.asarray([(pair[t][0][int(a*len(pair[t][0]))],pair[t][1][int(b*len(pair[t][1]))]) for t,(a,b)in zip(ix,u)],dtype='i8')

def fit(tag,config,host,panels,arm,run_seed,seed):
 x,y,moved,anchors=host
 di,ti,lab,dj,tj,du,tu,pairs=panels
 tm=time.time()
 torch.manual_seed(seed);rng=np.random.default_rng(seed)
 aux=arm in ('both','exposure','rewired','null','ligand')
 compare=arm in ('both','preference','rewired','null','ligand')
 if arm=='rewired':y=moved
 if arm=='ligand':y=torch.zeros_like(y)
 device=Assembly()
 opt=torch.optim.AdamW(device.parameters(),lr=.0039,weight_decay=.075)
 epochs=18
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,.00038)
 loss_trace=[];weights={};times=0
 # No receptive split indicators or membership flags are model features.
 for epoch in range(1,epochs+1):
  order=rng.permutation(len(lab));device.train()
  trace=[]
  for ids in np.array_split(order,max(1,math.ceil(len(order)/384))):
   # A row can occur in more than one matched pair. Identical inputs share
   # a single dropout realization within this step.
   k=len(ids);u=contrast(pairs[0],rng,52)if compare else np.empty((0,2),'i8')
   v=contrast(pairs[1],rng,52)if compare else np.empty((0,2),'i8')
   extra=np.concatenate([u,v],0);mix=np.r_[ids,extra.ravel()]
   unique,loc=np.unique(mix,return_inverse=True);loc=loc.ravel()
   rep=device.encode(x[di[unique]],y[ti[unique]])
   h=device.combine(rep)[loc]
   target=lab[ids]
   likelihood=F.binary_cross_entropy_with_logits(h[:k,0],target)
   loss=likelihood+.066*F.binary_cross_entropy_with_logits(h[:k,3],target)
   if compare and len(extra):
    r=h[k:,0].view(-1,2)
    plus=F.softplus(r[:,1]-r[:,0])
    if len(u):loss=loss+.31*plus[:len(u)].mean()
    if len(v):loss=loss+.23*plus[len(u):].mean()
   if aux:
    a,b,ma,mb=(s[loc[:k]]for s in rep)
    sh=rng.permutation(k)
    if arm=='null':
     # Both arms keep the same panel breadth loss. This comparison
     # removes the true linkage only from the contrastive task.
     sh2=rng.permutation(k);yes=device.combine((a,b[sh2],ma,mb[sh2]))[:,4]
    else:yes=h[:k,4]
    no=device.combine((a,b[sh],ma,mb[sh]))[:,4]
    # Shuffling samples the product of marginals. Chance draws of genuine
    # documents are part of that distribution, with no weak label assigned.
    exposure=.5*(F.softplus(-yes).mean()+F.softplus(no).mean())
    panel=(F.smooth_l1_loss(h[:k,6],du[ids])+F.smooth_l1_loss(h[:k,7],tu[ids]))*.5
    loss=loss+.43*exposure+.18*panel
   opt.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(device.parameters(),2.5)
   opt.step();trace.append(float(likelihood.detach()))
  scheduler.step();loss_trace.append(float(np.mean(trace)))
  if epoch in (9,12,15,18):
   times+=1
   for key,x0 in device.state_dict().items():weights[key]=weights.get(key,0)+x0.detach().clone()*.25
 assert times==4 and np.isfinite(loss_trace).all()
 # Verify persisted state and one-at-a-time outputs at the measured precision.
 path=STORE/tag/config['id']/f'{arm}_{run_seed}.pt';path.parent.mkdir(exist_ok=True,parents=True)
 tmp=path.with_suffix('.part')
 torch.save(dict(state=weights,seed=seed,arm=arm,config=config),tmp);tmp.replace(path)
 net=Assembly()
 net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state']);net.eval()
 with torch.no_grad():
  output=net(x[dj],y[tj]).numpy()
  index=np.unique([0,len(dj)//2,len(dj)-1])
  check=np.concatenate([net(x[dj[[k]]],y[tj[[k]]]).numpy()for k in index])
  delta=float(np.max(np.abs(check-output[index])))
  assert delta<.0005 and np.isfinite(output).all()
 return output,dict(weights=sha(path),trace=loss_trace,seconds=time.time()-tm,seed=seed,singleton=delta)

def compute(task):
 tag,sd,c=task
 torch.set_num_threads(1)
 z,_=DATA[sd];i,j=cut(z['fold'],c)
 disjoint(z,i,j)
 key=f'{sd}_{c:02d}'
 where=HERE/'fits'/tag
 p=where/(key+'.npz');receipt=p.with_suffix('.json')
 cfg={'tag':tag,'id':key,'allocation':int(sd),'cell':int(c),'train':digest(i),'query':digest(j),
      'sign':digest(z['y'][i]),'views':VIEW_HASH,'source':CODE,'archive':FILES[tag]}
 if receipt.exists():
  got=get(receipt);assert got['config']==cfg and got['predictions']==sha(p)
  for name,note in got['models'].items():assert sha(STORE/tag/key/(name+'.pt'))==note['weights']
  return got
 now=time.time()
 di,ti=z['drug'][i].astype('i8'),z['t'][i].astype('i8')
 dj,tj=z['drug'][j].astype('i8'),z['t'][j].astype('i8')
 label=z['y'][i].astype('f')
 assert set(np.unique(label))=={0.,1.}
 def breadth(idx):
  v=np.log1p(np.bincount(idx)[idx]);return torch.tensor((v-v.mean())/max(1.e-6,v.std()),dtype=torch.float32)
 panels=(di,ti,torch.from_numpy(label),dj,tj,breadth(di),breadth(ti),
         (known_contrasts(di,label),known_contrasts(ti,label)))
 scores={};ledger={}
 for run_seed in STARTS:
  seed=int((sd*1301+run_seed*931+c*19937)%2147483646+1)
  bank=inputs(tag,z,i,j,seed)
  scores.update({k+str(run_seed):v for k,v in bank[-1].items()})
  for arm in ARMS:
   a,record=fit(tag,cfg,bank,panels,arm,run_seed,seed)
   ledger[arm+'_'+str(run_seed)]=record
   scores[arm]=scores.get(arm,0.)+a/len(STARTS)
 save(p,**scores,train=i,held=j)
 out=dict(config=cfg,models=ledger,predictions=sha(p),cells=len(j),seconds=time.time()-now)
 write(receipt,out);log('ISSUED',tag,key,len(ledger),len(j),round(time.time()-now,1))
 return out
def assemble(tag,models):
 record={}
 for sd,(z,baseline)in DATA.items():
  output={k:np.full((len(z['y']),8),np.nan,'f')for k in ARMS}
  for c in range(16):
   packet=array(HERE/'fits'/tag/f'{sd}_{c:02d}.npz')
   i,j=cut(z['fold'],c)
   np.testing.assert_array_equal(packet['train'],i);np.testing.assert_array_equal(packet['held'],j)
   for k in ARMS:output[k][j]=packet[k]
  scores={k:baseline[k]for k in ('initial','reference','midpoint','point_base')}
  for k,u in output.items():
   assert np.isfinite(u).all()
   scores[k]=u[:,0]
   scores[k+'_plus']=baseline['midpoint']+.32*u[:,0]
   scores[k+'_interact']=baseline['midpoint']+.52*u[:,3]
   scores[k+'_balanced']=baseline['reference']+.32*u[:,0]
  scores['consensus']=baseline['midpoint']+.36*np.mean([output[k][:,0]for k in ('both','direct','preference','exposure')],axis=0)
  scores['contextual']=baseline['midpoint']+.43*(output['both'][:,0]-output['null'][:,0])
  scores['interaction']=baseline['midpoint']+.46*(output['both'][:,3]+output['preference'][:,3])*.5
  record[sd]=(z,scores)
 sign_report(tag,HERE,record,'both_plus',CODE,models,['both_plus','both','null','rewired','direct'])
def run(tag):
 global A,DATA,VIEW_HASH,CODE
 A,VIEW_HASH=views(tag,list(DRUG)+list(TARGET)+['linked','meta'])
 DATA=prepare(tag)
 CODE={k:sha(ROOT/k)for k in ('base20.py','coexposure20.py','COEXPOSURE.md')}
 tasks=[(tag,sd,c)for sd in SEEDS for c in range(16)]
 import multiprocessing as mp
 torch.set_num_threads(1)
 with ProcessPoolExecutor(max_workers=THREADS,mp_context=mp.get_context('fork'))as pool:
  models=list(pool.map(compute,tasks))
 assemble(tag,models)
if __name__=='__main__':
 with threadpool_limits(1):
  for tag in sys.argv[1:]:run(tag)
