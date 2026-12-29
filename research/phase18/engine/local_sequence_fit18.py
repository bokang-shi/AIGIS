"""Scheduled training and resumption for the residue-conditional receptor model."""
from local_sequence_data18 import *
from local_sequence_model18 import Learner,MODES,objective
import torch,gc,argparse
from types import SimpleNamespace
DEFAULT=85173
BASE=['local_sequence_data18.py','local_sequence_model18.py','local_sequence_fit18.py','local_sequences18.json']
def setup(dev):
 assert SCOPE=='publication'
 torch.set_num_threads(TH)
 torch.backends.cuda.matmul.allow_tf32=False
 if dev=='cuda'and LOCAL:torch.cuda.set_per_process_memory_fraction(float(os.getenv('AA_FRACTION','.22')))
def registry_data(probe=False):
 if LOCAL:
  assert probe
  return prepare()
 d=verified('sequence_history')
 assert d['protocol']==sha(CONTRACT)and d['generator']==sha(Path(__file__).with_name('local_sequence_data18.py'))
 return read(ROOT/'registry.npz')
def population(z):
 hit=z['contact_rows'];target=z['assay_rows']
 p=np.bincount(target,minlength=N).astype('f8')
 c=np.bincount(hit,minlength=N).astype('f8')
 direct=np.flatnonzero(p);contact=np.flatnonzero(c)
 assert len(direct)==1593 and len(contact)==1412
 return SimpleNamespace(target=target,hit=hit,prob=p/p.sum(),chem=c/c.sum(),a=direct,c=contact)
def tensors(z,dev,training=True):
 def copy(x):return torch.as_tensor(x,device=dev)
 items=('offset','length','centres','rotated','sequence','permutation')
 b=SimpleNamespace(**{k:copy(z[k])for k in items})
 b.span=torch.arange(-K//2+1,K//2+1,device=dev)[None,None]
 assert b.span.shape==(1,1,K)
 b.empirical=(torch.arange(WIDTH,device=dev)>=GENERAL).float()
 obs=np.flatnonzero(~z['risk'])
 x=np.load(locate('registry/full/esm.npy'),mmap_mode='r')
 assert x.shape==(N,3,1280)
 ref=np.array(x[:,-1],dtype='f')
 norm=((ref-ref[obs].mean(0))/ref[obs].std(0).clip(.025)).clip(-5.,5.)
 b.esm=copy(norm.astype('f2'))
 # Historical molecule scaling never uses a scored query.
 mat=np.load(locate('training/molecule.npy'),mmap_mode='r')
 keys=np.unique(z['ligand']);mean=np.zeros(384,'f8');square=mean.copy()
 for j in range(0,len(keys),12000):
  v=mat[keys[j:j+12000]].astype('f8');mean+=v.sum(0);square+=(v*v).sum(0)
 mean=mean/len(keys);sd=np.sqrt((square/len(keys)-mean*mean).clip(.035**2))
 b.mean=copy(mean.astype('f'));b.sd=copy(sd.astype('f'))
 if not training:return b
 for k in ('entity','ligand','response','potency','measured','weights','fp','interface'):
  setattr(b,k,copy(z[k]))
 x=np.load(locate('training/prints.npy'),mmap_mode='r')
 if dev=='cuda':b.fps=copy(np.array(x))
 else:b.fps=copy(x.copy())
 b.molecules=torch.empty(mat.shape,device=dev,dtype=torch.float16)
 for j in range(0,len(mat),12000):
  sub=slice(j,j+12000)
  b.molecules[sub]=((copy(np.array(mat[sub])).float()-b.mean)/b.sd).clip(-5.,5.)
 # Attenuate generic co-factors, accounting for reciprocal coverage.
 freq=np.bincount(z['contact_rows'])[z['contact_rows']]
 cov=z['contact_frequency'][z['entity']]
 w=(freq+4.)**-.22*(cov+1.)**-.46
 b.cweight=copy((w/w.mean()).clip(.12,4.).astype('f'))
 return b
def select(h,ix,rng,dev,examples=112,extra=48):
 def choice(n,k):return rng.integers(n,size=k,dtype=np.int32)
 c=choice(len(h.hit),examples)
 u,v=h.target[ix],h.hit[c]
 # Label-independent extras stabilize the denominator for low-degree rows.
 r=np.unique(np.concatenate([u,v,h.a[choice(len(h.a),extra)],h.c[choice(len(h.c),extra)]]))
 ap=h.prob[r];cp=h.chem[r]
 # Approximate probability of occurrence ignoring finite-population
 # sampling within the assay batch. The shared receptor set is balanced
 # across the two questions, not drawn from the late test distributions.
 p=1.-((1.-ap)**len(ix)*(1.-cp)**examples*
       (1.-(ap>0)/len(h.a))**extra*(1.-(cp>0)/len(h.c))**extra)
 assert p.min()>0
 def t(x):return torch.as_tensor(x,device=dev)
 inc=t(p.astype('f'))
 return SimpleNamespace(assay=t(ix),contact=t(c),proteins=t(r),known=t(np.searchsorted(r,u)),
   bound=t(np.searchsorted(r,v)),observed=t(ap>0),structural=t(cp>0),a_probability=inc,c_probability=inc)
def protocol(mode,seed):
 return dict(mode=mode,seed=seed,epochs=18,keep=[2,6,12,18],rate=.00147,batch=512,weight_decay=.072,
  clip=1.7,aux=112,extra=48,version={k:sha(Path(__file__).with_name(k))for k in BASE},
  axis=AXIS,materials=sha(CONTRACT),scope=SCOPE)
def place(mode,seed):
 tag=mode+'_'+str(seed);return 'local_sequence_fit_'+tag,M/'local_seq'/tag
def store(path,**v):
 t=tmp(path);torch.save(v,t);t.replace(path)
def restore(path,dev):
 return torch.load(path,weights_only=True,map_location=dev)
def epoch(model,h,b,dev,cfg,k,opt,scheduler,maxsteps=None):
 start=time.time();step=cfg['seed']+1797*k
 torch.manual_seed(step)
 rng=np.random.default_rng(step);batch=cfg['batch']
 pick=rng.permutation(len(h.target)).astype('i4')
 model.train();losses=[]
 for j in range(0,len(pick),batch):
  if maxsteps and len(losses)>=maxsteps:break
  w=select(h,pick[j:j+batch],rng,dev,cfg['aux'],cfg['extra'])
  opt.zero_grad(set_to_none=True);value,logs=objective(model,b,w)
  value.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'])
  opt.step();scheduler.step()
  losses.append(torch.cat((logs,gn.view(1))))
  if (j//batch+1)%200==0:
   stamp(cfg['mode'],k,len(losses),'loss',round(float(torch.stack(losses[-200:])[:,0].mean()),4),round(time.time()-start,1))
 v=torch.stack(losses);assert torch.isfinite(v).all()
 means=v.mean(0).cpu().tolist()
 info=dict(epoch=k,steps=len(losses),seconds=round(time.time()-start,3),mean=means,
  vram=int(torch.cuda.max_memory_allocated()/2**20)if dev=='cuda'else None)
 stamp(cfg['mode'],k,np.round(means,3),info['seconds'],info['vram'])
 return info
def train(mode,seed,dev,probe=0,materials=None):
 cfg=protocol(mode,seed);tag,root=place(mode,seed)
 if not probe and (J/(tag+'.json')).exists():assert verified(tag)['cfg']==cfg;return
 torch.manual_seed(seed)
 if materials is None:
  z=registry_data(bool(probe));h=population(z);b=tensors(z,dev);del z;gc.collect()
 else:h,b=materials
 n=math.ceil(len(h.target)/cfg['batch']);model=Learner(mode).to(dev)
 opt=torch.optim.AdamW(model.parameters(),lr=cfg['rate'],weight_decay=cfg['weight_decay'])
 scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['rate'],epochs=cfg['epochs'],
             steps_per_epoch=n,pct_start=.14,div_factor=10.)
 resumes=root/'resume.pt';hist=[]
 if resumes.exists()and not probe:
  pack=restore(resumes,dev);assert pack['cfg']==cfg
  hist=pack['hist'];model.load_state_dict(pack['model'])
  opt.load_state_dict(pack['opt']);scheduler.load_state_dict(pack['scheduler'])
 for k in range(len(hist)+1,cfg['epochs']+1):
  hist.append(epoch(model,h,b,dev,cfg,k,opt,scheduler,probe))
  if probe:return
  if k in cfg['keep']:store(root/f'e{k}.pt',cfg=cfg,step=k,model=model.state_dict())
  store(resumes,cfg=cfg,hist=hist,model=model.state_dict(),opt=opt.state_dict(),scheduler=scheduler.state_dict())
 info=root/'trace.json'
 write(info,dict(rows=hist,fields='loss report active reverse conditional pX contact contact_reverse localization gradient'.split()))
 done(tag,[info,resumes]+[root/f'e{x}.pt'for x in cfg['keep']],cfg=cfg,source=sha(J/'sequence_history.json'),
  device=torch.cuda.get_device_name(),assay=len(h.target),structural=len(h.hit))
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--seed',type=int,default=DEFAULT);a.add_argument('--modes',nargs='+',choices=MODES)
 a.add_argument('--probe',type=int,default=0);a.add_argument('--cpu',action='store_true')
 args=a.parse_args();dev='cpu'if args.cpu else 'cuda';setup(dev)
 assert not(LOCAL or args.cpu)or args.probe
 modes=args.modes or [MODES[SLOT-1]]
 z=registry_data(args.probe);h=population(z);b=tensors(z,dev);del z;gc.collect()
 for mode in modes:train(mode,args.seed,dev,args.probe,(h,b))
if __name__=='__main__':main()
