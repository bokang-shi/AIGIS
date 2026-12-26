"""Endpoint and exposure supervision on donor studies with separate molecular and protein towers."""
from pred18 import *
from torch import nn
import torch.nn.functional as TF
import random,argparse,copy,signal
def standardize(a,train,ok=None):
 g=a[train if ok is None else train[ok[train]]].astype('f')
 avg=g.mean(0);sd=g.std(0).clip(.0001)
 x=((a.astype('f')-avg)/sd).clip(-6,6)
 if ok is not None:x[~ok]=0
 return x
def features(p,which):
 z=axis();don=np.unique(p['target'])
 base=features18()
 feats=[standardize(base[:,j,:],don) for j in range(3)]
 if which in ('shape','shape_only','context','multigraph'):
  s=read(I/'structure/shape.npz')
  assert np.array_equal(s['acc'],z['acc'])
  # Preserve structurally missing observations as missing, with explicit availability.
  shape=[standardize(s['features'],don,s['mask']),s['mask'].astype('f')[:,None],s['quality'][:,None].astype('f')]
  feats=shape if which=='shape_only'else feats+shape
 if which in ('context','multigraph'):
  from scipy.sparse import load_npz
  for bank in ('pfam','interpro'):
   mat=load_npz(A/'full'/(bank+'.npz')).tocsr().astype('f')
   meta=read(A/'full'/(bank+'_meta.npz'),'acc');assert np.array_equal(meta['acc'],z['acc'])
   # Donor-only columns and inverse counts. Sparse random projection is deterministic.
   freq=np.asarray(mat[don].sum(0)).ravel();ids=np.where(freq>0)[0]
   vals=normal(mat[:,ids].multiply(1/np.power(1+freq[ids],.25)).tocsr() @ np.random.default_rng(3709).standard_normal((len(ids),384),dtype='f'))
   feats.extend([standardize(vals,don,mat[:,ids].getnnz(1)>0),(mat.getnnz(1)>0).astype('f')[:,None]])
 x=np.column_stack(feats).astype('f')
 assert np.isfinite(x).all();return x
def biological_views(p,method):
 if method in ('esm','context','shape','shape_only','multigraph'):return features(p,method)
 if method=='shuffled':
  x=features(p,'esm')
  return x[np.random.default_rng(991).permutation(len(x))]
 if method=='esm_last':return features(p,'esm')[:,2560:]
 raise KeyError(method)
def fingerprint(bits,device):
 a=torch.as_tensor(bits,dtype=torch.uint8,device=device)
 return a
def unpack(x):
 sh=torch.arange(8,device=x.device,dtype=torch.uint8)
 return ((x[:,:,:,None]>>sh)&1).reshape(len(x),5,2048).float()
def precision(device):
 return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
class Block(nn.Module):
 def __init__(self,d,h,drop):
  super().__init__(); self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h),nn.GELU(),nn.Dropout(drop),nn.Linear(h,d))
 def forward(self,x):return x+self.ff(x)
class Enc(nn.Module):
 def __init__(self,d,h,k,drop,dep):
  super().__init__()
  self.encoder=nn.Sequential(nn.Dropout(drop*.5),nn.Linear(d,h,bias=False),nn.LayerNorm(h),nn.GELU(),*[Block(h,h*2,drop) for _ in range(dep)],nn.LayerNorm(h),nn.Dropout(drop),nn.Linear(h,k*3))
  self.k=k
 def forward(self,x):
  a=self.encoder(x);a=a.reshape(len(x),3,self.k).float()
  return TF.normalize(a,dim=-1)
class Net(nn.Module):
 def __init__(self,prot,extra,h,k,drop,depth):
  super().__init__()
  self.mol=Enc(10240+extra,h,k,drop,depth);self.seq=Enc(prot,h,k,drop,depth)
  self.logit=nn.Parameter(torch.tensor([0.,0.]))
 def molecule(self,a,aux=None):
  raw=unpack(a)
  raw=TF.normalize(raw,dim=2)*26.
  if self.training:
   gate=(torch.rand(len(a),5,1,device=a.device)>.12);gate[:,0]=True
   raw=raw*gate
  u=raw.flatten(1)
  if aux is not None:u=torch.cat([u,aux],dim=1)
  return self.mol(u)
 def scores(self,x,z):
  return (x[:,0]@z[:,0].T).float()*26,(x[:,1]@z[:,1].T).float()*14+self.logit[0],(x[:,2]@z[:,2].T).float()*18+self.logit[1]
def rawsave(path,state):
 p=tmp(path);torch.save(state,p);p.replace(path)
def student_batch(p,cfg,dev):
 tr,te=five(p);extra=extratest=None
 if cfg['chem']=='sketch':
  a=np.load(D/'molecule.npy',mmap_mode='r')
  assert 'packed' not in p
  z=standardize(a,p['lig'])
  extra=torch.tensor(z[p['lig']],device=dev);extratest=torch.tensor(z[p['ix']],device=dev)
  del a,z
 xp=fingerprint(tr,dev);xq=fingerprint(te,dev)
 h=biological_views(p,cfg['view']);hp=torch.tensor(h,device=dev)
 targets,y,ix=p['target'],p['label'],p['x']
 don,ic=np.unique(targets,return_inverse=True);ic=ic.ravel()
 num=np.bincount(ic);na=np.bincount(ic,weights=y);nw=num-na
 # Log propensity correction, estimated exclusively from donors.
 poww=cfg['balance'];wr=(num[ic]+12.)**(-poww)
 ww=(wr/wr.mean()).clip(.10,10)
 px=np.asarray(p['px'],'f')
 e=np.where(np.isfinite(px),np.clip(px-6,-2,2),y*2-1).astype('f')
 dat=[torch.as_tensor(x,dtype=t,device=dev)for x,t in [(ix,torch.long),(ic,torch.long),(y,torch.float32),(ww,torch.float32),(e,torch.float32),(don,torch.long)]]
 return xp,xq,hp,extra,extratest,dat
def train(p,cfg,outdir,dev='cuda',sample=False):
 seed=cfg['seed'];epochs=cfg['epochs'];batch=cfg['batch'];h=cfg['width'];k=cfg['dim']
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
 xp,xq,hp,extra,extratest,dat=student_batch(p,cfg,dev)
 q,t,y,w,mag,don=dat
 m=Net(hp.shape[1],extra.shape[1]if extra is not None else 0,h,k,cfg['drop'],cfg['depth']).to(dev)
 opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=.02,fused=True)
 steps=math.ceil(len(q)/batch);updates=steps*epochs
 lr=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['lr'],total_steps=updates,pct_start=.10,div_factor=8.,final_div_factor=150.)
 start=0;history=[];ck=outdir/'resume.pt';last=outdir/'model.pt'
 token=hashlib.sha256((json.dumps(cfg,sort_keys=True)+groupcheck(p)+str(axis()['axis_sha256'])).encode()).hexdigest()
 if ck.exists():
  bag=torch.load(ck,map_location=dev,weights_only=True)
  assert bag['token']==token
  m.load_state_dict(bag['state']);opt.load_state_dict(bag['opt']);lr.load_state_dict(bag['lr']);start=bag['epoch'];history=bag['history']
  torch.cuda.set_rng_state(bag['cuda'].cpu());torch.set_rng_state(bag['cpu'].cpu());del bag
  stamp('resuming epoch',start)
 # Separate conditional outcome, evidence retrieval and measured weak objectives.
 dtype=precision(dev)
 stamp('training',p['name'],cfg,len(don),len(xp),hp.shape,steps,'parameters',sum(v.numel()for v in m.parameters()))
 for epoch in range(start,epochs):
  m.train();perm=torch.randperm(len(q),device=dev);acc=torch.zeros(5,device=dev);epoch_start=time.time()
  for step in range(steps):
   ix=perm[step*batch:(step+1)*batch];qid=q[ix];tid=t[ix];yy=y[ix];ww=w[ix]
   ar=torch.arange(len(ix),device=dev)
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=dtype):
    a=m.molecule(xp[qid],extra[qid]if extra is not None else None)
    b=m.seq(hp[don]);relevance,active,weak=m.scores(a,b)
   # Unknown pairs compete in retrieval only. They never enter measured binary supervision.
   pos=TF.cross_entropy(relevance,tid,reduction='none',label_smoothing=.012)
   neg=TF.cross_entropy(weak,tid,reduction='none',label_smoothing=.012)
   pred=active[ar,tid];bce=TF.binary_cross_entropy_with_logits(pred,yy,reduction='none')
   yyw=yy*.76+(1-yy)*1.57
   l1=(ww*pos*(.08+.92*yy)).mean()
   l2=(ww*bce*yyw).mean()
   l3=(ww*neg*(1-yy)).mean()
   # Potency margin is only an auxiliary label for measured events, never emitted as a calibrated dose.
   l4=(ww*TF.smooth_l1_loss(pred,mag[ix]*1.5,reduction='none')).mean()
   loss=l1+cfg['conditional']*l2+.52*l3+cfg['margin']*l4
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.5);opt.step();lr.step()
   acc+=torch.stack([loss,l1,l2,l3,l4]).detach()
   if sample and step==3:break
  vals=(acc/(step+1)).tolist()
  assert np.isfinite(vals).all(),vals
  log=dict(epoch=epoch+1,loss=vals[0],retrieval=vals[1],conditional=vals[2],weak=vals[3],aux=vals[4],lr=lr.get_last_lr()[0],seconds=time.time()-epoch_start)
  history.append(log);stamp(epoch+1,'loss',round(vals[0],5),'BCE',round(vals[2],5),'sec',round(log['seconds'],1))
  if (epoch+1)%4==0 or epoch+1==epochs or sample:
   state=dict(token=token,cfg=cfg,epoch=epoch+1,state=m.state_dict(),history=history)
   if not sample:rawsave(ck,{**state,'opt':opt.state_dict(),'lr':lr.state_dict(),'cuda':torch.cuda.get_rng_state(),'cpu':torch.get_rng_state()})
   table(outdir/'fit.tsv',history)
   if epoch+1 in cfg['save']or epoch+1==epochs or sample:
    rawsave(outdir/(f'epoch{epoch+1:03d}.pt'if epoch+1<epochs else 'model.pt'),state)
  if sample:break
 if start==epochs and not last.exists():rawsave(last,dict(token=token,cfg=cfg,epoch=epochs,state=m.state_dict(),history=history))
 return m,hp,xq,extratest,dtype
@torch.no_grad()
def infer(p,trained,folder,tag):
 m,hp,xq,aux,dtype=trained;m.eval();n=len(xq)
 with torch.autocast('cuda',dtype=dtype):z=torch.cat([m.seq(chunk)for chunk in hp.split(4096)])
 names=('exposure','measured','combined')
 col={k:Collector(p,tag+'_'+k)for k in names}
 for i in range(0,n,512):
  sl=slice(i,min(n,i+512))
  with torch.autocast('cuda',dtype=dtype):
   u=m.molecule(xq[sl],aux[sl]if aux is not None else None)
   a,b,c=m.scores(u,z)
  for k,x in zip(names,(a,b,a+.8*TF.logsigmoid(b)-.12*c)):
   col[k].add(i,x)
 return [t.finish(folder)for t in col.values()]
def runfit(name,tag,cfg,sample=False):
 p=panel(name)
 nm=f'{tag}_{name}';root=M/'twins'/nm
 stamp('begin',nm,summary(p),torch.__version__,torch.cuda.get_device_name())
 if (J/(nm+'.json')).is_file()and not sample:
  prev=verified(nm);assert prev['cfg']==cfg;stamp('completed previously',nm);return
 pack=train(p,cfg,root,'cuda',sample)
 paths=[];metrics=[]
 for sub in [name]+(['offaxis_natural','offaxis_c34_clean']if name=='offaxis'else []):
  pp=p
  if sub!=name:
   pp=panel(sub);assert all(np.array_equal(pp[k],p[k])for k in ('lig','target','tr'))
   assert cfg['chem']=='fp'
   pack=(pack[0],pack[1],fingerprint(pp['packed'],'cuda'),None,pack[-1])
  for path,met in infer(pp,pack,O/'twins'/sub,tag):
   paths.append(path);metrics.append(met)
 report=F/'twins'/(nm+'.tsv');table(report,metrics);paths.append(report)
 paths+=list(root.glob('epoch*.pt'))+[root/'fit.tsv']
 if not sample:
  paths+=[root/'model.pt']
  done(nm,paths,cfg=cfg,**summary(p),peak_bytes=torch.cuda.max_memory_allocated())
def plan(profile,seed):
 cfg=dict(seed=seed,epochs=32,batch=1536,width=640,dim=160,depth=2,drop=.20,lr=.0016,balance=.24,conditional=2.0,margin=.11,view='esm',chem='fp',save=[12])
 if profile=='fusion':cfg.update(view='context',epochs=40,width=768,dim=192,balance=.34,conditional=2.7,lr=.0014,drop=.24,save=[16])
 if profile=='perm':cfg.update(view='shuffled')
 if profile=='geom':cfg.update(view='shape_only')
 if profile=='sketch':cfg.update(view='shape',chem='sketch',drop=.24)
 if profile=='chem':cfg.update(view='esm_last',balance=0,conditional=.65,margin=0)
 return cfg
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--profile',default='seq');parser.add_argument('--seed',type=int,default=8121);parser.add_argument('--sample',action='store_true');parser.add_argument('--panels',default='offaxis,prot0,family1');parser.add_argument('--run');args=parser.parse_args()
 assert torch.cuda.is_available()
 torch.set_float32_matmul_precision('high')
 tag=args.run or ('t_'+args.profile+'_'+str(args.seed))
 cfg=plan(args.profile,args.seed);name=args.panels.split(',')[SLOT-1]
 runfit(name,tag,cfg,args.sample)
