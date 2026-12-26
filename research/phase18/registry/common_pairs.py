"""Fit two complementary Phase XVII PairSpace objectives on a clean donor-only subset."""
from common_data import *
from share.pair_space import PairSpace
from share.receptor_field import projected_inputs
import torch,time,math,gc
SETTINGS=(
 dict(lr=.004,prior=.70,balance=.23,response=1.,positive=0.,epochs=8,seed=41771,width=192,rank=64,dropout=.15),
 dict(lr=.0033,prior=.25,balance=.08,response=2.4,positive=.12,epochs=9,seed=41781,width=320,rank=128,dropout=.18))
BS=1536
def model(j):
 cfg=SETTINGS[j]
 return PairSpace(384,1280,cfg['width'],cfg['rank'],cfg['dropout'],activation=.8)
def data(h,axis,device):
 chosen=np.random.default_rng(123).choice(h.library,min(32768,len(h.library)),replace=False)
 sample=h.raw[np.sort(chosen)]
 xm=sample.mean(0,dtype='f8').astype('f');xs=sample.std(0,dtype='f8').astype('f').clip(.0003)
 d=axis['legacy_to_row'][h.donors];assert np.all(d>=0)
 e=np.load(F/'esm.npy',mmap_mode='r')[d,2].astype('f')
 em=e.mean(0,dtype='f8').astype('f');es=e.std(0,dtype='f8').astype('f')
 v=(e-em)/np.maximum(es,.08*es.mean())
 v=v/np.linalg.norm(v,axis=1,keepdims=True).clip(1.e-8)*np.sqrt(np.float32(e.shape[1]))
 raw=torch.empty((len(h.library),384),dtype=torch.float32,device=device)
 for i in range(0,len(h.library),8192):
  sl=slice(i,i+8192);raw[sl].copy_(torch.from_numpy(projected_inputs(h.raw[h.library[sl]],xm,xs)))
 ligand=torch.as_tensor(h.lig,device=device,dtype=torch.long);target=torch.as_tensor(h.target,device=device,dtype=torch.long)
 y=torch.as_tensor(h.y,dtype=torch.float32,device=device)
 return NS(x=raw,t=torch.as_tensor(v,dtype=torch.float32,device=device),i=ligand,r=target,y=y,
           meta=dict(x_mu=xm,x_std=xs,t_mu=em,t_std=es,donors=h.donors),device=device)

def train(h,b,j):
 opt=SETTINGS[j];start=time.perf_counter()
 d=h.path;ckpt=d/f'pair{j}.pt';seq=opt['epochs']
 key=digest(json.dumps(dict(cfg=opt,rows=array_digest(h.tr),version=sha(W/'common_pairs.py'),library=sha(S/'share/pair_space.py')),sort_keys=True))
 torch.manual_seed(opt['seed'])
 net=model(j).to(b.device)
 optim=torch.optim.AdamW(net.parameters(),lr=opt['lr'],weight_decay=.02)
 schedule=torch.optim.lr_scheduler.OneCycleLR(optim,opt['lr'],epochs=seq,steps_per_epoch=math.ceil(len(h.tr)/BS),pct_start=.18,div_factor=6.,final_div_factor=18.)
 count=torch.bincount(b.r).float()
 weight=(count[b.r]+12).pow(-opt['balance'])*torch.bincount(b.i)[b.i].float().pow(-.32)
 weight/=weight.mean()
 correction=opt['prior']*(count+3.).log().reshape(1,-1)
 losses=[];start_epoch=0
 if ckpt.exists():
  q=torch.load(ckpt,map_location='cpu',weights_only=True)
  if q['key']!=key or q['device']!=b.device:raise ValueError('Incompatible resume checkpoint')
  net.load_state_dict(q['net']);optim.load_state_dict(q['optimizer']);schedule.load_state_dict(q['schedule'])
  torch.set_rng_state(q['rng'])
  if b.device=='cuda':torch.cuda.set_rng_state(q['gpu_rng'])
  losses=q['losses'];start_epoch=q['epoch']
  del q
 for epoch in range(start_epoch,seq):
  net.train();total=torch.zeros((),device=b.device)
  for ix in torch.randperm(len(b.i)).split(BS):
   ix=ix.to(b.device)
   optim.zero_grad(set_to_none=True)
   loss=net.objective(b.x[b.i[ix]],b.t,b.r[ix],b.y[ix],correction,weight[ix],opt['response'],opt['positive'])
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
   optim.step();schedule.step()
   total.add_(loss.detach()*len(ix))
  losses.append(total.item()/len(h.tr))
  assert np.isfinite(losses[-1])
  state=dict(key=key,net=net.state_dict(),optimizer=optim.state_dict(),schedule=schedule.state_dict(),
             epoch=epoch+1,rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()if b.device=='cuda'else None,
             losses=losses,device=b.device)
  q=tmp(ckpt);torch.save(state,q);q.replace(ckpt)
  if epoch==0 or epoch==seq-1:print(h.prefix,h.fold,'PairSpace',j,epoch+1,'objective',round(losses[-1],5),'seconds',round(time.perf_counter()-start,2),flush=True)
 assert len(losses)==seq
 return dict(settings=opt,epochs=len(losses),losses=losses,checkpoint=str(ckpt.name),sha256=sha(ckpt))
def run(prefix,fold,device):
 d=dataset(prefix,fold)
 path=d/'pairs.json'
 if path.exists():
  t=json.loads(path.read_bytes())
  for q in [d/'pair0.pt',d/'pair1.pt',d/'moments.npz']:assert t['outputs'][label(q)]['sha256']==sha(q)
  for q in [d/'indices.npz',F/'esm.npy']:assert t['inputs'][label(q)]['sha256']==sha(q)
  print('Verified completed pairs',prefix,fold,flush=True);return
 begin=time.perf_counter()
 h=bank(prefix,fold)
 a=read(F/'axis.npz')
 b=data(h,a,device)
 npz(d/'moments.npz',**b.meta)
 completed=[train(h,b,j)for j in range(len(SETTINGS))]
 final(f'full/phase17/fits/{prefix}/{fold}/pairs',[W/'common_pairs.py',W/'common_data.py',S/'share/pair_space.py',S/'share/receptor_field.py'],
    [BANK,F/'esm.npy',F/'axis.npz',d/'indices.npz',R17/'study.npz'],[d/'moments.npz',d/'pair0.pt',d/'pair1.pt'],
    fits=completed,seconds=time.perf_counter()-begin,torch=str(torch.__version__),device=device,batch=BS)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('prefix',nargs='+',choices=COHORTS)
 p.add_argument('--fold',nargs='+',choices=FOLDS,default=FOLDS);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
 args=p.parse_args()
 if args.device=='cuda':torch.cuda.set_per_process_memory_fraction(min(.9,2.75*2**30/torch.cuda.get_device_properties(0).total_memory))
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 for cohort in args.prefix:
  for fold in args.fold:
   run(cohort,fold,args.device);gc.collect()

