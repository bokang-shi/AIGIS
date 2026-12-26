"""Train two Joint Prediction heads and two matched controls on seven non-overlapping 2024 libraries."""
from paths18 import *
import torch
import net18 as net
from threadpoolctl import threadpool_limits
from types import SimpleNamespace as NS
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'renewal'))
import roster18 as ro
import argparse
ROOT=R/'community'
SEEDS=(97103,377779,732301)
SPECS=(('self','blend'),('gated','blend'),('attention','blend'),('attention','sham'),('gated','circle'),('attention','circle'))
EPOCH=19;BATCH=224
def base():
 assert LOCAL and SCOPE=='publication'and __debug__
 pins={}
 for k in ('history','screen'):
  ro.expect(k);pins[k]=sha(ro.mark(k))
 for k in ('community_edges','residual_measure_early','residual_measure_recent'):
  v=verified(k);pins[k]=sha(J/(k+'.json'))
  if k=='community_edges':
   assert v['plan']==sha(H/'PLAN.md')and v['code']==sha(H/'library18.py')
 q=read(ro.ROOT/'queries.npz','row','fold','slate','train_group','fit_row','fit_t','fit_y')
 n=len(q['train_group']);assert n==22294 and (q['fold'][n:]<0).all()and(q['fold'][:n]>=0).all()
 nb=read(ro.ROOT/'neighbour.npz','real_id','real_feature')
 t=nb['real_id'];x=nb['real_feature'].astype('f')/2048.
 known=read(ro.ROOT/'update.npz','known')['known']
 past=read(R/'residual/early.npz','x','ids','row','veto')
 recent=read(R/'residual/recent.npz','x','ids','row')
 assert np.array_equal(q['row'],read(ROOT/'library.npz','row')['row'])
 for a in (past,recent):
  assert np.array_equal(a['ids'],t)and np.array_equal(a['row'],q['row'])
 z=net.inputs(t,q['slate'],known,x,past['x'],recent['x'])
 group=np.unique(q['train_group'],return_inverse=True)[1].ravel()
 correction=np.maximum(1.,np.bincount(group)[group]/120.)**(-.35)
 mask=~past['veto'].any(1)
 return NS(n=n,q=q,pins=pins,x=torch.as_tensor(z,device='cuda'),t=t,known=known,ok=mask,
  w=torch.as_tensor(correction,device='cuda',dtype=torch.float32),width=z.shape[2])
def graph_for(a,k):
 x=read(ROOT/'library.npz',k,k+'_sim')
 assert (a.q['fold'][x[k]]==a.q['fold'][:,None]).all()and np.min(x[k])>=0
 g=net.attach(a.t,x[k],x[k+'_sim'],a.known)
 y=net.targets(a.q['fit_row'],a.q['fit_t'],a.q['fit_y'],a.n,g.t)
 assert y.shape==(a.n,net.K)and set(np.unique(y))=={-1,0,1}
 detail={str(sign):[int((y[:,:w]==sign).sum())for w in [10,18,net.K]]for sign in [-1,1]}
 stamp(k,detail)
 return g,torch.tensor(y,device='cuda'),detail
@torch.no_grad()
def forecast(model,a,g,ix,blank=False):
 model.eval();scores=[]
 for i in ix.split(256):
  pred,mask=model(a.x,g,i,silence=blank)
  scores.append(torch.sigmoid(pred).masked_fill(~mask[:,:,None],0.))
 y=torch.cat(scores)
 assert torch.isfinite(y).all()
 return y
def run(a,g,y,kind,k,seed,detail,tiny=False):
 name=f'{kind}_{k}_{seed}';tag='community_fit_'+name
 f=ROOT/'nets'/(name+'.pt')
 pins=dict(**a.pins,trainer=sha(Path(__file__)),architecture=sha(Path(net.__file__)))
 if (J/(tag+'.json')).exists()and not tiny:
  meta=verified(tag);assert meta['pins']==pins;stamp('retained',name);return
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 ids=torch.as_tensor(np.flatnonzero(a.ok[:a.n]),device='cuda')
 if tiny:ids=ids[:2*BATCH]
 test=torch.arange(a.n,len(a.x),device='cuda')
 clock=time.time()
 m=net.Joint(a.width,kind).cuda()
 optimizer=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.018,fused=True)
 epochs=2 if tiny else EPOCH
 sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0025,epochs=epochs,
  steps_per_epoch=math.ceil(len(ids)/BATCH),pct_start=.17,div_factor=7.,final_div_factor=8.)
 curve=[]
 for e in range(epochs):
  m.train();losses=[]
  for i in ids[torch.randperm(len(ids),device='cuda')].split(BATCH):
   optimizer.zero_grad(set_to_none=True)
   out=m(a.x,g,i)
   value=net.loss(out,y[i],a.w[i])
   value.backward()
   torch.nn.utils.clip_grad_norm_(m.parameters(),1.8,foreach=True)
   optimizer.step();sched.step();losses.append(value.detach())
  loss=torch.stack(losses).mean().item();assert math.isfinite(loss)
  curve.append(dict(epoch=e+1,loss=loss,seconds=round(time.time()-clock,2)))
  if e in (0,4,10,epochs-1):stamp(name,curve[-1])
  if not tiny and (e+1)%5==0:
   recovery=ROOT/'stages'/(name+'.pt')
   q=tmp(recovery)
   torch.save(dict(epoch=e+1,model=m.state_dict(),pins=pins,seed=seed,shape=a.width),q);q.replace(recovery)
 before=forecast(m,a,g,test[:90])
 if tiny:
  after=forecast(m,a,g,test[:90].flip(0)).flip(0)
  torch.testing.assert_close(before,after,rtol=1.e-5,atol=1.e-6)
  assert torch.isfinite(forecast(m,a,g,test[:90],True)).all()
  return
 assert not f.exists()
 q=tmp(f)
 torch.save({k:v.detach().cpu()for k,v in m.state_dict().items()},q)
 replay=net.Joint(a.width,kind).cuda();replay.load_state_dict(torch.load(q,map_location='cpu',weights_only=True))
 torch.testing.assert_close(forecast(replay,a,g,test[:90]),before,rtol=0.,atol=0.)
 q.replace(f)
 done(tag,[f],kind=kind,edges=k,seed=seed,pins=pins,curve=curve,coverage=detail,shape=a.width,
  n_train=len(ids),params=sum(p.numel()for p in m.parameters()),batch=BATCH,torch=str(torch.__version__))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');args=parser.parse_args()
 torch.set_float32_matmul_precision('high');torch.set_num_threads(2)
 a=base();stamp(a.x.shape,a.n)
 for k in ('blend','sham','circle'):
  g,y,detail=graph_for(a,k)
  for name,edge in SPECS:
   if k==edge:
    for seed in (SEEDS[:1]if args.quick else SEEDS):
     run(a,g,y,name,k,seed,detail,args.quick)
  del g,y
if __name__=='__main__':
 with threadpool_limits(2):main()
