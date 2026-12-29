"""Fit the entire measured receptor bank, plus new offers. Do not open later outcomes."""
from prepare18 import *
import context18 as model
EPOCHS=16;BATCH=128;SEEDS=(101833,794789,190121)
ARM=model.FAMILIES
def signatures(a):
 return dict(**a.pins,plan=sha(H/'PLAN.md'),data=sha(H/'prepare18.py'),inputs=sha(H/'bank18.py'),
   trainer=sha(Path(__file__)),architecture=sha(H/'context18.py'))
def examples(a,b):
 dev=b.device
 pair=torch.as_tensor(a.data['fit_row'],device=dev,dtype=torch.long)
 assert pair.min()>=0 and int(pair.max())<a.n
 t=torch.as_tensor(a.data['fit_t'],device=dev)
 y=torch.as_tensor(a.data['fit_y'],device=dev)*2-1
 # Integer addresses are used for the label join only.
 truth=torch.zeros((a.n,b.width),device=dev,dtype=torch.int8)
 for start in range(0,len(pair),2048):
  j=slice(start,start+2048);qs=pair[j]
  ok=(b.ids[qs]==t[j,None])&b.valid[qs]
  assert ok.sum(1).max()<=1
  left,right=torch.where(ok);assert not truth[qs[left],right].any()
  truth[qs[left],right]=y[j][left].to(torch.int8)
 g=np.unique(a.data['train_group'],return_inverse=True)[1].ravel()
 w=torch.as_tensor((np.maximum(1.,np.bincount(g)[g]/100.))**(-.36),device=dev,dtype=torch.float32)
 cols=torch.arange(b.width,device=dev)
 known=cols<b.earlier
 rows=torch.as_tensor(np.flatnonzero(~a.veto[:a.n]),device=dev,dtype=torch.long)
 cover={k:dict(full=int((truth==v).sum()),narrow=int((truth.gather(1,b.small[:a.n])==v).sum()),rare=int((truth[:,b.earlier:]==v).sum()))for k,v in [('active',1),('weak',-1)]}
 stamp('available',cover)
 return NS(truth=truth,w=w,known=known,rows=rows,coverage=cover)
def output(net,b,d,i):
 mask=b.valid[i]
 logits=net(b.raw[i],mask,d.known[None].expand(len(i),-1))
 return logits,mask
def train(a,b,d,arm,seed,quick=False):
 f=DEST/'weights'/(arm+'_'+str(seed)+'.pt')
 tag='arena_'+arm+'_'+str(seed)
 pins=signatures(a)
 if not quick and (J/(tag+'.json')).exists():
  m=verified(tag)
  assert m['inputs']==pins and m['arm']==arm and m['seed']==seed and m['curve'][-1]['epoch']==EPOCHS
  return
 time0=time.time();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 net=model.Compete(arm).to(b.device)
 opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.023,fused=True)
 rows=d.rows if not quick else d.rows[:BATCH*5];episodes=EPOCHS if not quick else 2
 schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0031,epochs=episodes,steps_per_epoch=math.ceil(len(rows)/BATCH),pct_start=.21,
    div_factor=8.,final_div_factor=12.)
 curve=[]
 for epoch in range(episodes):
  losses=[];net.train()
  for i in rows[torch.randperm(len(rows),device=b.device)].split(BATCH):
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    logits,mask=output(net,b,d,i)
    loss=model.loss(logits,d.truth[i],mask,d.known[None].expand(len(i),-1),d.w[i],arm=='roles')
   loss.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),2.2,foreach=True)
   opt.step();schedule.step();losses.append(loss.detach())
  trainloss=torch.stack(losses).mean().item();assert np.isfinite(trainloss)
  curve.append(dict(loss=trainloss,elapsed=time.time()-time0,epoch=epoch+1))
  if epoch in (0,3,7,11,15):stamp(arm,seed,epoch+1,round(trainloss,6),round(time.time()-time0,1),int(torch.cuda.max_memory_allocated()/2**20))
  if (epoch+1)%4==0 and epoch+1<episodes and not quick:
   p=DEST/'checkpoints'/f'{arm}_{seed}.pt';u=tmp(p)
   torch.save(dict(state=net.state_dict(),epoch=epoch+1,optimizer=opt.state_dict(),schedule=schedule.state_dict(),rng=torch.cuda.get_rng_state()),u)
   u.replace(p)
 net.eval()
 with torch.inference_mode():
  ix=rows[:16];post,m=output(net,b,d,ix)
  assert torch.isfinite(post).all()
  if quick:
   again,_=output(net,b,d,ix.flip(0))
   torch.testing.assert_close(post,again.flip(0),atol=1.e-4,rtol=1.e-5);return
  u=tmp(f)
  torch.save({k:v.cpu()for k,v in net.state_dict().items()},u)
  test=model.Compete(arm).cuda().eval();test.load_state_dict(torch.load(u,map_location='cpu',weights_only=True))
  after,_=output(test,b,d,ix)
  torch.testing.assert_close(after,post,atol=0,rtol=0)
  u.replace(f)
 done(tag,[f],inputs=pins,curve=curve,seed=seed,arm=arm,parameters=sum(p.numel()for p in net.parameters()),
    n=len(rows),coverage=d.coverage,batch=BATCH,version=str(torch.__version__))
def main():
 assert LOCAL and SCOPE=='publication'
 settings();a=inputs();b,meta=assemble(a)
 reg='arena_bank'
 pins=signatures(a)
 if (J/(reg+'.json')).exists():
  saved=verified(reg)
  assert saved['pins']==pins and saved['summary']['opportunities']==meta['opportunities']
 elif '--quick'not in sys.argv:
  done(reg,[],pins=pins,summary=meta,earlier=tf.BANK,study=tf.ASSAY,guard=tf.GUARD)
 d=examples(a,b)
 if '--quick'in sys.argv:
  for arm in ('roles','density'):train(a,b,d,arm,SEEDS[0],True)
  return
 for seed in SEEDS:
  for arm in ARM:
   train(a,b,d,arm,seed)
   gc.collect()
if __name__=='__main__':
 with threadpool_limits(2):main()
