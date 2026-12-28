"""A conditional response classifier over individual, doubly excluded evidence sets."""
from base20 import *
import multiprocessing as mp
import torch
from torch import nn
from torch.nn import functional as F

NAME='examples_a'
HERE=RUN/NAME
STORE=Path(os.environ['XX'])/'models/crossed'/NAME
DCH=('drug_fp','drug_graph','drug_graph0','drug_middle','drug_end')
PCH=('prot_local','prot_esm','prot_protbert','bio_domain','bio_molecular','bio_pathway','bio_cavity','bio_physical')
PINS={'bindingdb':'59135531cd80b40ea0c055aaef37c32f1efd077ca37feb40a1945c9326f60806',
      'biosnap':'0e39e2668409d99f15742d05838be03f4c418eefa63d1e4f42e15cb773ef4f35'}
ARMS={'joint':'aligned','shuffled':'permute','molecule':'no_protein','preference':'aligned','sign':'aligned','neutral':'aligned'}
WIDTH=12;VOTES=5;HIDDEN=32;SIZE=27;EPOCHS=20
STARTS=[29009,58711]

def ids(z,key,bank,q):
 a,f=np.unique(z[key][bank],return_inverse=True)
 b,g=np.unique(z[key][q],return_inverse=True)
 return a,b,f.ravel(),g.ravel()

def channels(fields,query,bank):
 m=np.stack([A[k][np.ix_(query,bank)]for k in fields],2)
 v=(m-m.mean(1,keepdims=True))/np.maximum(1.e-5,m.std(1,keepdims=True))
 v=np.asarray(v.clip(-4.,8.)*.35,dtype='f')
 return v

def degree(index,y):
 n=np.bincount(index).astype('f')
 m=np.bincount(index,y).astype('f')/(n+2.)
 return np.log1p(n[index])/4.,m[index]

def local(z,bank,query,seed):
 disjoint(z,bank,query)
 assert len(bank)>WIDTH
 d,qd,id0,iq=ids(z,'drug',bank,query)
 p,qp,ip0,jq=ids(z,'t',bank,query)
 u=channels(DCH,qd,d);v=channels(PCH,qp,p)
 # Chemistry and receptor evidence are independently measured. No row IDs,
 # true assay participation or held label enters a search or covariate.
 a=.46*u[:,:,0]+.54*u[:,:,1:].mean(2)
 b=.64*v[:,:,:3].mean(2)+.36*v[:,:,3:].mean(2)
 y=2*z['y'][bank].astype('f')-1.
 dm,ds=degree(id0,y);pm,ps=degree(ip0,y)
 rng=np.random.default_rng(seed)
 order=rng.permutation(len(p));alternate=ip0.copy()
 flip=np.arange(len(p));flip[order]=np.roll(order,1)
 alternate=flip[ip0]
 assert not np.any(ip0==alternate)
 signs=np.column_stack([y,ds,ps,np.full(len(y),y.mean(),'f')])
 wires=np.repeat(np.eye(4,dtype='f'),WIDTH,0)
 # Random tie ordering independent of the response. This is shared across
 # all interventions and kept vanishingly small relative to view precision.
 jitter=rng.uniform(-1.e-6,1.e-6,len(bank)).astype('f')
 def retrieve(mode):
  protein=mode!='no_protein'
  h=alternate if mode=='permute'else ip0
  out=np.empty((len(query),4*WIDTH,SIZE),'f')
  for start in range(0,len(query),128):
   sl=slice(start,start+128);i=iq[sl];j=jq[sl]
   da=a[np.ix_(i,id0)]
   if protein:
    db=b[np.ix_(j,h)]
    scores=[da+.115*db,db+.115*da,.55*da+.45*db,np.minimum(da,db)+.19*(da+db)]
   else:
    scores=[da,u[:,:,0][np.ix_(i,id0)],u[:,:,1][np.ix_(i,id0)],u[:,:,3][np.ix_(i,id0)]]
   # No sorting by sign. Duplicate support across the searches is retained
   # to convey agreement and vote specificity.
   top=np.concatenate([np.argpartition(-w+jitter,WIDTH-1,axis=1)[:,:WIDTH]for w in scores],1)
   mt=id0[top];pt=h[top]
   pu=u[i[:,None],mt];pv=v[j[:,None],pt]if protein else np.zeros(top.shape+(len(PCH),),'f')
   left=a[i[:,None],mt];right=b[j[:,None],pt]if protein else np.zeros_like(left)
   title=np.stack([left,right,left*right,np.minimum(left,right),dm[top],pm[top]if protein else np.zeros_like(left)],2)
   tail=signs[top]
   if not protein:tail[:,:,2]=0.
   out[sl]=np.concatenate([pu,pv,title,np.broadcast_to(wires,(len(i),)+wires.shape),tail],2)
  return out
 return {k:retrieve(k)for k in ('aligned','permute','no_protein')}

def design(z,i,j,c,sd):
 where=np.full(len(z['y']),-1,'i4');r=np.r_[i,j];where[r]=np.arange(len(r))
 data={k:np.full((len(r),4*WIDTH,SIZE),np.nan,'f')for k in ('aligned','permute','no_protein')}
 roles=np.unique(z['fold'][i]);assert len(roles)==9
 record={}
 for role in [*roles,c]:
  if role==c:b,t=i,j
  else:
   eligible,q=cut(z['fold'][i],role);b,t=i[eligible],i[q]
  assert not np.intersect1d(b,j).size
  result=local(z,b,t,int(sd)*1999+int(c)*137+int(role)*43)
  for k,x in result.items():
   assert np.all(np.isnan(data[k][where[t]]))
   data[k][where[t]]=x
  record[str(int(role))]=dict(context=digest(b),response=digest(z['y'][b]),receiver=digest(t),labels=len(b),targets=len(t))
 assert all(np.isfinite(x).all()for x in data.values())
 return {k:torch.from_numpy(x)for k,x in data.items()},record

class Listener(nn.Module):
 def __init__(self):
  super().__init__()
  self.encode=nn.Sequential(nn.Linear(SIZE,HIDDEN),nn.SiLU(),nn.Linear(HIDDEN,HIDDEN),nn.SiLU())
  self.vote=nn.Linear(HIDDEN,VOTES)
  self.decision=nn.Linear(HIDDEN,HIDDEN)
  self.revisit=nn.Sequential(nn.Linear(HIDDEN,HIDDEN),nn.SiLU(),nn.Linear(HIDDEN,VOTES))
  self.classifier=nn.Sequential(nn.Linear(HIDDEN*2+VOTES*4,56),nn.SiLU(),nn.Dropout(.15),nn.Linear(56,1))
 def forward(self,x):
  h=self.encode(x)
  a=self.vote(h).softmax(1)
  perception=torch.bmm(a.transpose(1,2),h).mean(1)
  b=(torch.log(a.clamp_min(1.e-8))+self.revisit(h+self.decision(perception)[:,None,:])).softmax(1)
  context=torch.bmm(b.transpose(1,2),h).mean(1)
  tell=torch.cat([(a*x[:,:,-4:-3]).sum(1),(b*x[:,:,-4:-3]).sum(1),a.square().sum(1),b.square().sum(1)],1)
  return self.classifier(torch.cat([perception,context,tell],1)).flatten()

def pairs(group,label):
 g=np.asarray(group).astype('i8')
 pos=np.bincount(g,weights=label);neg=np.bincount(g,weights=1-label)
 chosen=np.flatnonzero((pos>0)&(neg>0))
 items=[]
 for k in chosen:
  ids=np.flatnonzero(g==k)
  u,v=ids[label[ids]>0],ids[label[ids]==0]
  # Limit the influence of exceptionally wide panels.
  i=np.arange(0,len(u)*len(v),max(1,len(u)*len(v)//240))
  items.append(np.column_stack([u[i//len(v)],v[i%len(v)]]))
 return np.concatenate(items)if items else np.empty((0,2),'i8')

def state(net,arm,x):
 if arm=='sign':
  other=x.clone();other[:,:,-4:]*=-1
  a,b=net(torch.cat((x,other))).chunk(2)
  return .5*(a-b)
 return net(x)
def predict(net,arm,x):
 net.eval()
 with torch.no_grad():return torch.cat([state(net,arm,u) for u in x.split(512)]).numpy()

def train(task,arm,x,label,contrasts,seed,path):
 tic=time.time();n=len(label)
 torch.manual_seed(seed)
 rng=np.random.default_rng(seed)
 y=torch.from_numpy(label)
 if arm=='neutral':
  x=x.clone();x[:,:,-3:]=0.
 model=Listener()
 opt=torch.optim.AdamW(model.parameters(),lr=.0023,weight_decay=.015)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00018)
 history=[]
 for epoch in range(EPOCHS):
  loss_sum=0.
  for take in np.array_split(rng.permutation(n),max(1,(n+319)//320)):
   k=len(take)
   if arm=='preference':
    extra=np.concatenate([pool[rng.integers(0,len(pool),32)]for pool in contrasts if len(pool)])
    ix,loc=np.unique(np.r_[take,extra.ravel()],return_inverse=True)
    logits=state(model,arm,x[ix])[loc.ravel()]
   else:logits=state(model,arm,x[take])
   err=F.binary_cross_entropy_with_logits(logits[:k],y[take])
   if arm=='preference':
    e=logits[k:].view(-1,2)
    err=err+.63*F.softplus(e[:,1]-e[:,0]).mean()
   opt.zero_grad(set_to_none=True);err.backward()
   nn.utils.clip_grad_norm_(model.parameters(),3.)
   opt.step();loss_sum+=float(err.detach())*k
  history.append(loss_sum/n);scheduler.step()
 assert np.isfinite(history).all()
 pred=predict(model,arm,x[n:]);assert np.isfinite(pred).all()
 # The support is a set. Search names are features and move with their tokens.
 batch=x[n:n+16]
 reverse=predict(model,arm,batch.flip(1))
 assert np.max(abs(reverse-pred[:len(batch)]))<1.e-4
 tmp=path.with_suffix('.part')
 torch.save(dict(arm=arm,task=task,seed=seed,weights=model.state_dict(),history=history),tmp)
 tmp.replace(path)
 twin=Listener();twin.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['weights'])
 np.testing.assert_allclose(pred[:len(batch)],predict(twin,arm,batch),rtol=1.e-5,atol=1.e-5)
 return pred,dict(hash=sha(path),seconds=time.time()-tic,loss=history[-1])

def compute(task):
 tag,sd,c=task
 now=time.time();key=f'{sd}_{c:02d}'
 folder=HERE/'fits'/tag;folder.mkdir(exist_ok=True,parents=True)
 path=STORE/tag/key;path.mkdir(parents=True,exist_ok=True)
 p=folder/(key+'.npz');card=p.with_suffix('.json')
 z,_=DATA[sd];i,j=cut(z['fold'],c);disjoint(z,i,j)
 cfg=dict(cohort=tag,assignment=int(sd),cell=int(c),train=digest(i),held=digest(j),y=digest(z['y'][i]),
          version=str(torch.__version__),program=CODE,axes=VIEW_HASH,starts=STARTS)
 if card.exists():
  saved=get(card)
  # The four small integer assignments predate explicit int promotion.
  # A prior assignment is admissible only when every context seed was
  # representable in int32 and every other source hash agrees exactly.
  old=dict(cfg,program=dict(CODE,**{'examples20.py':'a63759a017dbb2770c9ef07ababc89015bb299660a050be00ce09d06d16a6749'}))
  assert saved['config']==cfg or (0<sd*1999+15*180<2**31 and saved['config']==old)
  assert saved['forecast']==sha(p)
  for k,r in saved['runs'].items():assert sha(path/k)==r['hash']
  return saved
 x,roles=design(z,i,j,c,sd);log('RETRIEVED',tag,key,len(i),len(j),round(time.time()-now,1))
 label=z['y'][i].astype('f')
 contrast=[pairs(z[k][i],label)for k in ('drug','t')]
 assert sum(map(len,contrast))>0
 values={};runs={}
 for start in STARTS:
  seed=int((start*5107+sd*979+c*2053)%2147483646+1)
  for method,branch in ARMS.items():
   leaf=f'{method}_{start}.pt';q=path/leaf;rc=q.with_suffix('.json');score=q.with_suffix('.npy')
   if rc.exists():
    info=get(rc)
    assert info['config']==cfg and info['meta']['hash']==sha(q)and info['test']==sha(score)
    pred=np.load(score,allow_pickle=False);meta=info['meta']
   else:
    pred,meta=train(cfg,method,x[branch],label,contrast,seed,q)
    np.save(score,pred,allow_pickle=False)
    write(rc,dict(config=cfg,meta=meta,test=sha(score)))
   values[method]=values.get(method,0.)+pred/len(STARTS)
   runs[leaf]=meta
   if c==0:log('PREDICT',tag,key,leaf,round(meta['seconds'],1))
 save(p,**values,train=i,held=j)
 record=dict(config=cfg,forecast=sha(p),episodes=roles,runs=runs,runtime=time.time()-now)
 write(card,record)
 log('FINISHED',tag,key,len(runs),round(time.time()-now,1))
 return record

def assemble(tag,ledger):
 d=RUN/'compromise_a/report'/tag;stamp=d/'verified.json'
 assert sha(stamp)==PINS[tag]and sha(d/'forecasts.npz')==get(stamp)['files']['forecasts.npz']
 old=array(d/'forecasts.npz');res={}
 for sd,(z,b)in DATA.items():
  np.testing.assert_array_equal(z['fold'],old['fold'+str(sd)])
  existing=dict(zip(old['names'].tolist(),old[str(sd)].T,strict=True))
  val={k:np.full(len(z['y']),np.nan,'f')for k in ARMS}
  for c in range(16):
   i,j=cut(z['fold'],c)
   rec=array(HERE/'fits'/tag/f'{sd}_{c:02d}.npz')
   np.testing.assert_array_equal(rec['held'],j);np.testing.assert_array_equal(rec['train'],i)
   for k in ARMS:
    assert np.isnan(val[k][j]).all()
    val[k][j]=rec[k]
  m={k:existing[k]for k in ('midpoint','reference','point_base','aligned_independent','aligned_both_conditional')}
  np.testing.assert_allclose(m['midpoint'],b['midpoint'],atol=1.e-7)
  pred=m['aligned_independent']
  for arm,v in val.items():
   assert np.isfinite(v).all()
   m[arm]=v;m[arm+'_plus']=pred+.32*v
   m[arm+'_conditional']=m['aligned_both_conditional']+.32*v
  avg=(val['joint']+val['preference']+val['sign'])/3.
  m['blend']=pred+.34*avg
  m['blend_mid']=m['midpoint']+.34*avg
  m['specific']=pred+.40*(val['joint']-val['molecule'])
  m['aligned_increment']=pred+.40*(val['joint']-val['shuffled'])
  m['response_increment']=pred+.40*(val['joint']-val['neutral'])
  m['both']=.5*(m['aligned_both_conditional']+pred)+.34*avg
  res[sd]=(z,m)
 sign_report(tag,HERE,res,'joint_plus',dict(source=CODE,parent=PINS[tag]),ledger,
  ['aligned_independent','aligned_both_conditional','molecule','shuffled','neutral','joint','shuffled_plus','molecule_plus'])

def run(tag):
 global DATA,A,VIEW_HASH,CODE
 A,VIEW_HASH=views(tag,DCH+PCH)
 DATA=prepare(tag)
 CODE={k:sha(ROOT/k)for k in ('base20.py','examples20.py','CONTEXT.md','score20.py')}
 tasks=[(tag,int(sd),c)for sd in SEEDS for c in range(16)]
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 with ProcessPoolExecutor(max_workers=THREADS,mp_context=mp.get_context('fork'))as pool:
  ledger=list(pool.map(compute,tasks))
 assemble(tag,ledger)
if __name__=='__main__':
 with threadpool_limits(1):run(sys.argv[1])
