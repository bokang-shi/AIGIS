"""Matched counterfactuals for the weighted ligand and target alignment."""
from lexical_infer18 import *
from lexical_net18 import WIDTH,unit,objective
TESTS=['sequence','wrong','articles','no_sign','direct']
SEEDS5=[912372,18324,343671,551203,612325]
def inputs():
 return guard()|{n:sha(HERE/n)for n in ['semantic_fit18.py','lexical_infer18.py','MATCHED_ALIGNMENT.md']}
def ident(m):
 assert m in TESTS
 return 'weighted_'+m
class Matched(Align):
 # Keep the same number and order of dropout calls as the original model,
 # even on structurally bypassed branches. Only model evidence changes.
 def __init__(self,name):
  super().__init__('balanced');assert name in [*TESTS,'full'];self.name=name
 def encode(self,d):
  i,w=d.wrong if self.name=='wrong'else d.words
  b=self.embed(i,per_sample_weights=self.drop(w.float()))
  f=self.text(self.drop(b))
  g=self.seq(self.drop(d.sequence.float()))
  h=(0. if self.name=='sequence'else 1.)*f+(0. if self.name=='articles'else 1.)*g
  x=self.common(h)
  return unit(x[:,:-1]+.55*h)*d.mask[:,None,None],x[:,-1]*d.mask
 def molecule(self,d,s,q):
  if self.name!='direct':return super().molecule(d,s,q)
  x=self.query(self.drop(d.m[q].float()))
  base=unit(x);bias=self.offset(x)[:,0]
  a=d.x[q].float();h=a.amax(1,keepdim=True)
  _=self.gate(torch.cat((a,a-h,self.order[None,:,None].expand(len(a),-1,-1)),2))
  return base,bias
 def logits(self,query,protein):
  a,b=super().logits(query,protein)
  return a,torch.zeros_like(b) if self.name=='no_sign'else b
def rebuild(f,name):
 model=Matched(name)
 model.load_state_dict({k:torch.tensor(v)for k,v in read(f).items()})
 return model.cuda().eval()
def seal(d):
 # Compare the unobstructed branch against the already fitted architecture,
 # including masking, sampling and gradients on a real dated minibatch.
 i=torch.arange(512,device='cuda')
 net=Align('balanced').cuda();alt=Matched('full').cuda()
 alt.load_state_dict(net.state_dict())
 def step(n):
  n.train();torch.manual_seed(6101)
  out,v=objective(n,d,i)
  out.backward()
  return v,torch.cuda.get_rng_state()
 x,g=step(net);y,h=step(alt)
 torch.testing.assert_close(x,y,atol=.000001,rtol=.000001)
 assert torch.equal(g,h)
 for p,q in zip(net.parameters(),alt.parameters(),strict=True):
  torch.testing.assert_close(p.grad,q.grad,atol=.00005,rtol=.001)
 for mode in TESTS:
  alt.zero_grad(set_to_none=True);alt.name=mode
  r,rng=step(alt);assert torch.isfinite(r).all()and torch.equal(h,rng),mode
  def zeros(mod):return all(y.grad is None or not torch.count_nonzero(y.grad)for y in mod.parameters())
  if mode=='articles':assert zeros(alt.seq)
  if mode=='sequence':assert zeros(alt.embed)and zeros(alt.text)
  if mode=='direct':assert zeros(alt.gate)and zeros(alt.relate)
  if mode=='no_sign':assert zeros(alt.offset)and alt.scales.grad[1].item()==0.
 stamp('equal loss, gradients, RNG and branch checks',x.tolist())
def train_one(d,cut,mode,seed,probe=False):
 key=ident(mode);tag=token(cut,key,seed);f=file_net(cut,key,seed)
 if not probe and (J/(tag+'.json')).exists():
  rec=verified(tag);assert rec['package']==inputs()
  return
 torch.manual_seed(seed);t=time.time()
 net=Matched(mode).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.07,fused=True)
 ema=copy.deepcopy(net).requires_grad_(False)
 logs=[];updates=0;epochs=2 if probe else EPOCHS
 for e in range(epochs):
  net.train();lr=.0018*(.16+.84*(1.+math.cos(math.pi*e/epochs))*.5)*min(1.,(e+1)/2.)
  for g in opt.param_groups:g['lr']=lr
  loss=[[],[]];start=time.time()
  v=batches(d,'balanced',10 if probe else 0)
  for k,q,b in v:
   opt.zero_grad(set_to_none=True)
   val,partial=objective(net,d[k],q)
   val.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
   with torch.no_grad():
    updates+=1
    torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.023,1./updates))
   loss[int(b)].append(partial)
  means=[torch.stack(data).mean(0).tolist()if data else None for data in loss]
  assert np.isfinite(means[0]).all()
  logs.append(dict(epoch=e+1,updates=updates,lr=lr,loss=means,seconds=time.time()-start))
  if (e+1)%4==0 or e==0:stamp(tag,e+1,round(time.time()-t,2),updates,means[0])
 sample=d[list(d)[-1]]
 if probe:
  import tempfile
  with tempfile.TemporaryDirectory()as root:
   z=Path(root)/'probe.npz';save(z,**parameters(ema))
   stamp('replayed',mode,concordance(ema,sample,rebuild(z,mode)))
  return
 save(f,**parameters(ema));delta=concordance(ema,sample,rebuild(f,mode))
 assert all(d[k].objective.split['last']<=(2021 if cut=='before'else 2023)for k in d)
 trace=F/'lexicon'/cut/(key+'_'+str(seed)+'_fit.json');write(trace,logs)
 done(tag,[f,trace],package=inputs(),cut=cut,model=key,seed=seed,history={k:v.objective.split for k,v in d.items()},
    next=CUTS[cut][1],encoder=LANG,molecule=DENSE,source={k:PIN[k] for k in d},max_delta=delta,
    updates=updates,epochs=epochs,torch=torch.__version__,gpu=torch.cuda.get_device_name(),seconds=time.time()-t)
def infer_one(cut,k,mode,seed,d,prior,probe):
 key=ident(mode);tag=marker(k,key,seed)
 if (J/(tag+'.json')).exists()and not probe:verified(tag);return
 train=token(cut,key,seed)
 rr=verified(train);assert rr['package']==inputs()and k in rr['next']
 assert max(v['last']for v in rr['history'].values())<=(2021 if k in DAYS else 2023)
 t=time.time();m=rebuild(file_net(cut,key,seed),mode)
 with torch.no_grad():
  assert np.array_equal(d.axis,np.arange(N))
  risk=torch.where(d.risk)[0];est=torch.where(~d.risk)[0]
  latent=m.encode(d);p=(latent,est,risk);count=len(d.origin)
  sample=torch.tensor([0,1,8,17,9,37,count-1,2,0,17],device='cuda')
  batch=classify(m,d,p,prior,sample,True)
  scalar=[classify(m,d,p,prior,i[None])for i in sample]
  for field,values in batch.items():
   other=torch.cat([a[field]for a in scalar])
   if values.is_floating_point():torch.testing.assert_close(values,other)
   else:assert torch.equal(values,other),field
  if probe:return
  rows={};q=torch.arange(count,device='cuda')
  for i,g in enumerate(q.split(192)):
   o=classify(m,d,p,prior,g)
   for field,x in o.items():
    if not i:rows[field]=torch.empty((count,*x.shape[1:]),dtype=x.dtype,device='cuda')
    rows[field][i*192:i*192+len(g)]=x
  for field,v in rows.items():
   assert torch.equal(v[sample],batch[field]),field
   if not v.is_floating_point():assert torch.all(d.risk[v.long()]==(field not in ('chemical','common','selective')))
  stored={name:z.cpu().numpy()for name,z in rows.items()}
  stored.update(origin=d.origin,recipient=latent[0].half().cpu().numpy(),bias=latent[1].cpu().numpy(),
     scale=m.scales.clamp(1.,3.85).exp().cpu().numpy(),present=d.mask.cpu().numpy())
  path=result(k,key,seed);save(path,**stored)
  done(tag,[path],cut=cut,model=key,panel=k,n=count,risk=len(risk),seed=seed,parity=len(sample),accessions=len(d.axis),
    weights=sha(J/(train+'.json')),attention=prior[2],release_code=sha(Path(__file__)),seconds=time.time()-t)
def run_matched(cut,modes,seeds,panels,probe=False):
 assert SCOPE=='publication' and all(k in CUTS[cut][1]for k in panels)
 environment();sequence=seq_source()
 dates=CUTS[cut][0]
 d={k:episode(k,sequence,True)for k in (dates[-1:]if probe else dates)}
 seal(d[dates[-1]])
 for seed in seeds:
  for mode in modes:
   train_one(d,cut,mode,seed,probe)
   gc.collect();torch.cuda.empty_cache()
 del d;gc.collect();torch.cuda.empty_cache()
 if probe:return
 for k in panels:
  inp=episode(k,sequence,False);prior=exposure(k,inp)
  for seed in seeds:
   for mode in modes:infer_one(cut,k,mode,seed,inp,prior,False)
  del inp;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',choices=TESTS,default=TESTS)
 p.add_argument('--cut',choices=CUTS,default='after');p.add_argument('--seeds',nargs='+',type=int,default=SEEDS5[:3])
 p.add_argument('--panels',nargs='+',default=None);p.add_argument('--probe',action='store_true')
 a=p.parse_args()
 with threadpool_limits(TH):run_matched(a.cut,a.modes,a.seeds,a.panels or (['offaxis']if a.cut=='after'else CUTS['before'][1]),a.probe)
