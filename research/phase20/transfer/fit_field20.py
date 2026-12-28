"""Independent competing-set fit from the 2024 cohort. No later signs."""
from select_field20 import *
import math,torch
from torch import nn
from torch.nn import functional as F
SEEDS=(28001,89083,285113)
STEPS=18
WIDTH=64
BS=176
GUARDED='bdc7bb58e7dc8f93a41637614cd4b35a3fd95dce6ded926cb0dd2c9f667078ed'
def provenance():
 return dict(menus=io.sha(DST/'menus.json'),source=io.sha(Path(__file__)),seeds=list(SEEDS),epochs=STEPS,
              batch=BS,width=WIDTH,auth=GUARDED,torch=str(torch.__version__))
def cases():
 meta,_=load()
 doc=read(DST/'menus.json');assert doc['spec']==schema()
 assert len(doc['records'])==len(STUDY)*12
 channels={}
 for tag in STUDY:
  x,k,j=files(0,tag);n=io.pin(j,doc['records'][f'0_{tag}'])
  assert n['spec']==doc['spec']and n['arm']==tag and not n['uses_outcomes']
  channels[tag]=n['names']
 keys=sorted(set().union(*channels.values()))
 assert all(not any(j in name for name in channels[t])for t in ('positive','chemical')for j in ('affinity','near_','dispersion','behind'))
 return meta,doc,channels,keys

def fetch(tag):
 ids=np.empty((ALL,BUDGET),'i2')
 names=channels[tag]
 values=np.empty((ALL,BUDGET,len(names)),'f2')
 used=np.zeros(ALL,bool)
 for k in range(12):
  x,p,j=files(k,tag)
  note=io.pin(j,catalog['records'][f'{k}_{tag}'])
  assert note['spec']==catalog['spec']and note['names']==names
  assert (note['arm'],note['slot'])==(tag,k)and not note['uses_outcomes']
  a=io.npfile(io.verified(p,note['ids']),'ix ids')
  io.equal(a.ix,meta.index[meta.slot==k],'field addresses')
  assert not used[a.ix].any()
  ids[a.ix]=a.ids;used[a.ix]=True
  values[a.ix]=np.load(io.verified(x,note['features']),mmap_mode='r')
 assert used.all() and ids.min()>=0 and ids.max()<N
 return ids,torch.from_numpy(values),[axis.index(v)for v in names]
class Competition(nn.Module):
 """Evaluate an offer using both its historical signal and its rivals."""
 def __init__(self,size):
  super().__init__()
  self.first=nn.Sequential(nn.Linear(size,WIDTH),nn.SiLU(),nn.LayerNorm(WIDTH),
                             nn.Linear(WIDTH,WIDTH),nn.SiLU(),nn.Dropout(.055))
  self.pick=nn.Linear(WIDTH,4)
  self.modify=nn.Sequential(nn.Linear(WIDTH*4,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))
  self.value=nn.Sequential(nn.LayerNorm(WIDTH),nn.SiLU(),nn.Linear(WIDTH,32),nn.SiLU(),nn.Linear(32,4))
 def forward(self,x):
  z=self.first(x)
  p=self.pick(z).softmax(1)
  # A four-head comparison with high scoring rivals. No other query is used.
  history=p.transpose(1,2)@z
  other=p.softmax(2)@history
  # Arithmetic and maximal context retain dilute and concentrated neighbourhoods.
  average=z.mean(1,keepdim=True).expand_as(z)
  leader=z.amax(1,keepdim=True).expand_as(z)
  r=self.modify(torch.cat((z,z-other,z-average,z-leader),2))
  return self.value(z+r)

def objective(pred,y,signed):
 win=(y>0).float()
 measured=y.ne(0)
 rank,active,report,sign=pred.unbind(-1)
 row=win.sum(1).clamp_min(1)
 mass=win/row[:,None]
 loss=-(rank.log_softmax(1)*mass).sum(1).mean()
 # Unobserved is an alternative for getting the active record. No unmeasured
 # response is used as evidence of pharmacological weakness.
 record=F.binary_cross_entropy_with_logits(active,win,reduction='none').sum(1)
 loss=loss+.48*(record/row).mean()
 if signed:
  seen=measured.float()
  obs=F.binary_cross_entropy_with_logits(report,seen,reduction='none').sum(1)
  conditional=F.binary_cross_entropy_with_logits(sign,win,reduction='none')
  loss=loss+.23*(obs/seen.sum(1).clamp_min(1)).mean()
  loss=loss+.91*(conditional*seen).sum()/seen.sum().clamp_min(1)
 return loss

def decode(z,signed):
 a,b,c,d=z.unbind(-1)
 main=.44*a.log_softmax(-1)+.56*F.logsigmoid(b)
 joint=F.logsigmoid(c)+F.logsigmoid(d)if signed else main
 return torch.stack((.67*main+.33*joint,main,joint,F.logsigmoid(d) if signed else main),2)
def fit_table(z,rows):
 ix=rows[::4]
 ref=z[ix].float().reshape(-1,z.shape[2])
 mu=ref.mean(0);sd=ref.std(0).clamp_min(.018)
 assert torch.isfinite(mu).all() and torch.isfinite(sd).all()
 return mu,sd
def path(tag,seed):
 prefix=f'{tag}_{seed}'
 return MODEL/(prefix+'.pt'),DST/(prefix+'.npz'),DST/(prefix+'.json')
def save_weights(f,obj):
 p=io.partial(f);torch.save(obj,p);p.replace(f);return io.sha(f)
def single(entry):
 tag,seed=entry;w,r,card=path(tag,seed);started=time.time()
 signed=ARMS[tag][0]
 setting=dict(tag=tag,seed=seed,plan=provenance(),fields=axis)
 if card.exists():
  done=read(card);assert done['config']==setting
  io.verified(w,done['weights']);io.verified(r,done['values'])
  return io.sha(card)
 ids,x,keep=fetch(tag)
 rows=torch.as_tensor(np.flatnonzero(~meta.exclude[:FIRST]),dtype=torch.long)
 assert len(rows)==20876
 y=meta.earlier.copy()
 if ARMS[tag][-1]=='scramble':
  y[meta.earlier_q,meta.earlier_i]=2*meta.swapped.astype('i1')-1
 if not signed:y=np.maximum(y,0)
 labels=torch.as_tensor(np.take_along_axis(y,ids[:FIRST].astype('i8'),axis=1),dtype=torch.int8)
 mu,sd=fit_table(x,rows)
 def enter(ix):
  current=((x[ix].float()-mu)/sd).clamp(-7.,7.)
  v=torch.zeros((len(ix),BUDGET,len(axis)),dtype=torch.float32)
  v[:,:,keep]=current
  return v
 torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed+1)
 net=Competition(len(axis))
 opt=torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.032)
 steps=(len(rows)+BS-1)//BS
 schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0035,epochs=STEPS,steps_per_epoch=steps,pct_start=.115)
 training=[]
 for epoch in range(STEPS):
  cur=rows[torch.randperm(len(rows),generator=rng)]
  net.train();total=0.;seen=0
  for idx in cur.split(BS):
   z=net(enter(idx))
   loss=objective(z,labels[idx],signed)
   opt.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
   opt.step();schedule.step();total+=loss.item()*len(idx);seen+=len(idx)
  assert seen==len(rows) and math.isfinite(total)
  training.append(total/seen)
  if epoch in (0,8,STEPS-1):io.say('STEP',tag,seed,epoch,round(training[-1],5),round(time.time()-started,2))
 # Store the exact weight state followed by reload and new application.
 state=dict(model=net.state_dict(),fields=axis,mean=mu,scale=sd,selected=keep,setting=setting)
 h=save_weights(w,state)
 restored=Competition(len(axis))
 saved=torch.load(w,weights_only=True,map_location='cpu')
 assert saved['setting']==setting
 restored.load_state_dict(saved['model']);restored.eval();net.eval()
 with torch.no_grad():
  now=enter(torch.arange(FIRST,FIRST+7))
  p=decode(restored(now),signed)
  torch.testing.assert_close(net(now),restored(now))
  # Singleton and simultaneous permutation of all 48 hypotheses.
  checks=[(p[:1]-decode(restored(now[:1]),signed)).abs().max().item(),
         (p-decode(restored(now.flip(1)),signed).flip(1)).abs().max().item()]
  assert max(checks)<1.e-4,checks
  scored=[]
  for idx in torch.arange(FIRST,ALL).split(BS):scored.append(decode(restored(enter(idx)),signed))
  v=torch.cat(scored).numpy()
 assert np.isfinite(v).all()and v.shape==(AFTER,BUDGET,4)
 sig=io.store(r,ids=ids[FIRST:],scores=v,rows=meta.row[FIRST:])
 receipt=io.note(card,dict(config=setting,loss=training,checks=checks,weights=h,values=sig,
                 history=2024,outcomes_2025=False,seconds=time.time()-started))
 io.say('FITTED',tag,seed,round(time.time()-started,2),receipt)
 return receipt
def run():
 global meta,catalog,channels,axis
 meta,catalog,channels,axis=cases()
 jobs=[(j,i)for i in SEEDS for j in STUDY]
 io.say('FITTING',len(jobs),len(axis))
 with ProcessPoolExecutor(max_workers=min(THREADS,24),mp_context=mp.get_context('fork'))as ex:tags=list(ex.map(single,jobs))
 note=io.note(DST/'trained.json',dict(config=provenance(),records={f'{j}_{i}':v for (j,i),v in zip(jobs,tags)}))
 io.say('SEALED',note)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 with threadpool_limits(1):run()
