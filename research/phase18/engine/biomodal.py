"""A second protein-conditioned architecture. Modality attention, bilinear retrieval,
and paired learning within the same study, endpoint, protein and assay."""
from fitting import *
def strict_ids():
 with (A/'full/legacy_adjudication.tsv').open(encoding='utf8')as f:
  rows=list(csv.DictReader(f,delimiter='\t'))
 r=np.zeros(len(axis()['acc']),bool)
 for x in rows:
  if not x['row']:continue
  k=int(x['row'])
  assert axis()['acc'][k]==x['acc']
  if x['status']=='canonical_exact':r[k]=True
 return r
def approved_obs(p):
 clean=strict_ids()
 use=clean[p['target']]
 # Known assay competition excludes deleted, equivocal, alternate-isoform and mismatched donor sequences.
 return use
def descriptor_blocks(p,variant):
 d=np.unique(p['target'][approved_obs(p)])
 v=read(A/'full/embeddings.npz');s=read(I/'structure/shape.npz')
 assert np.array_equal(v['acc'],axis()['acc'])and np.array_equal(s['acc'],v['acc'])
 e=features18();feats={};masks={}
 def add(name,x,ok=None):
  if ok is None:ok=np.ones(len(x),bool)
  assert len(x)==len(v['acc']) and np.isfinite(x).all()and ok[d].any()
  feats[name]=standardize(x,d,ok);masks[name]=ok
 for j in range(3):add('esm'+str(j),e[:,j,:])
 if variant not in ('seq','perm'):
  add('shape',s['features'],s['mask'])
  def group(name,keys):
   w=np.column_stack([v['quality'][:,list(v['names']).index(k),1] for k in keys])
   add(name,np.column_stack([v[k]for k in keys]+[w]),w.any(1))
  group('domain',['pfam','interpro'])
  if variant!='intrinsic':
   group('functions',['before24_mf','before24_bp','before24_cc'])
   if variant not in ('early','regional_early'):
    group('network',['reactome','complex','biogrid','string_experimental'])
    group('shape_net',['ontology_mf','ontology_bp','string_coexpression'])
  if variant in ('regions','regional_early'):
   r=A/'full';info=read(r/'esm_regions.npz')
   assert str(info['axis_sha256'])==str(axis()['axis_sha256']) and np.array_equal(info['length'],axis()['length'])
   dom=np.load(r/'esm_domain.npy',mmap_mode='r')
   for j in (1,2):
    assert np.array_equal(info['domain_mask'],np.any(dom[:,j]!=0,axis=1))
    add('pfregion'+str(j),dom[:,j],info['domain_mask'])
   for name in ('esm_quartiles','esm_segments'):
    x=np.load(r/(name+'.npy'),mmap_mode='r')
    key='quarter_mask' if name=='esm_quartiles' else 'segment_mask'
    for j in range(x.shape[1]):
     assert np.array_equal(info[key][:,j],np.any(x[:,j]!=0,axis=1))
     add(name+str(j),x[:,j],info[key][:,j])
 dtype={k:a.shape[1]for k,a in feats.items()}
 mat=np.column_stack(list(feats.values())).astype('f2')
 mask=np.column_stack(list(masks.values()))
 if variant=='perm':
  perm=np.random.default_rng(2861).permutation(len(mat))
  mat=mat[perm];mask=mask[perm]
 return mat,mask,dtype
def graphbank(p):
 path=O/'study_features.npy'
 assert path.is_file()and path.stat().st_size==1344713344
 return np.load(path,mmap_mode='r')
def chemstate(p):
 v=graphbank(p);train=np.unique(p['x'][approved_obs(p)])
 # Streaming two-pass scale estimates use donors alone.
 ids=p['lig'][train];total=np.zeros(v.shape[1],'d');sq=total.copy()
 for i in range(0,len(ids),4096):
  a=v[ids[i:i+4096]].astype('d');total+=a.sum(0);sq+=(a*a).sum(0)
 mu=total/len(ids);scale=(sq/len(ids)-mu**2).clip(1.e-6)**-.5
 return mu.astype('f'),scale.astype('f')
def bank(p,device,eval_only=False):
 mu,scale=chemstate(p);h=graphbank(p)
 a,b=five(p);ta=fingerprint(a,device)if not eval_only else None
 tb=fingerprint(b,device)
 if 'packed' in p:
  l=I/'evaluation'/p['name']
  z=read(Path(str(l)+'_features.npz'))
  assert str(z['panel_sha256'])==sha(l.with_suffix('.npz'))and z['valid'].all()
  u=np.column_stack([z['graph'],z['language']]).astype('f')
 else:u=h[p['ix']].astype('f')
 u=torch.as_tensor(((u-mu)*scale).clip(-5,5),device=device,dtype=torch.float16)
 if eval_only:return tb,u
 extra=torch.empty((len(a),h.shape[1]),dtype=torch.float16,device=device)
 for r in range(0,len(a),4096):
  f=h[p['lig'][r:r+4096]].astype('f')
  extra[r:r+4096]=torch.as_tensor(((f-mu)*scale).clip(-5,5),device=device)
 return ta,extra,tb,u
def contrast_cells(p,get='assay_group'):
 z=read(I/'evaluation/assay_training.npz')
 assert str(z['study_sha256'])==sha(B/'study.npz')
 mask=z['train_'+p['name']]&z['continuous_ok']&np.isin(z['row17'],p['tr'][approved_obs(p)])
 u=z['i'][mask];ti=axis()['legacy_to_row'][z['t'][mask]]
 assert np.isin(u,p['lig']).all()and (ti>=0).all()
 ids=np.searchsorted(p['lig'],u)
 group=z[get][mask];labels=z['y'][mask]
 G,bins=np.unique(group,return_inverse=True);bins=bins.ravel();j0=np.flatnonzero(labels==0);j1=np.flatnonzero(labels==1)
 j0=j0[np.argsort(bins[j0],kind='stable')];j1=j1[np.argsort(bins[j1],kind='stable')]
 A0=np.bincount(bins[j0],minlength=len(G));A1=np.bincount(bins[j1],minlength=len(G));valid=(A0>0)&(A1>0)
 cells=np.nonzero(valid)[0];beg0=A0.cumsum()-A0;beg1=A1.cumsum()-A1
 assert len(cells)>200
 return dict(ids=ids,t=ti,cells=cells,beg0=beg0,beg1=beg1,A0=A0,A1=A1,j0=j0,j1=j1)
def sampled_pairs(bank,n,rng):
 c=rng.choice(bank['cells'],size=n,replace=True)
 i0=bank['j0'][bank['beg0'][c]+rng.integers(bank['A0'][c])]
 i1=bank['j1'][bank['beg1'][c]+rng.integers(bank['A1'][c])]
 assert np.array_equal(bank['t'][i0],bank['t'][i1])
 return np.stack([bank['ids'][i1],bank['ids'][i0],bank['t'][i1]],axis=-1)
class ModalityAttention(nn.Module):
 def __init__(self,dims,h,drop,pools=4):
  super().__init__()
  self.sizes=tuple(dims.values());self.drop=drop
  self.first=nn.ModuleList(nn.Sequential(nn.Linear(d,h,bias=False),nn.LayerNorm(h)) for d in self.sizes)
  self.bank=nn.Parameter(torch.randn(len(dims),h)*.034)
  self.gate=nn.Sequential(nn.Linear(h,h//3),nn.SiLU(),nn.Linear(h//3,pools))
  self.mix=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*2),nn.GELU(),nn.Dropout(drop*.5),nn.Linear(h*2,h))
  self.trunk=nn.Sequential(nn.LayerNorm(h*pools),nn.Linear(h*pools,h*2),nn.GELU(),Block(h*2,h*3,drop),nn.LayerNorm(h*2))
 def forward(self,x,mask=None):
  q=torch.stack([layer(part)for layer,part in zip(self.first,torch.split(x,self.sizes,dim=1))],dim=1)
  q=q+self.bank
  if mask is None:mask=torch.ones(q.shape[:2],dtype=torch.bool,device=q.device)
  if self.training:
   keep=torch.rand(q.shape[:2],device=q.device)>self.drop
   keep[:,0]=1
   mask=mask&keep
  q=q+self.mix(q)
  a=self.gate(q).float().masked_fill(~mask[:,:,None],-1.e4).softmax(1)
  pools=torch.bmm(a.transpose(1,2),q)
  return self.trunk(pools.flatten(1))
class CrossModel(nn.Module):
 def __init__(self,dims,h,k,drop):
  super().__init__();self.k=k
  self.chem=ModalityAttention({**{str(j):2048 for j in range(6)},'language':768},h,drop)
  self.prot=ModalityAttention(dims,h,drop)
  self.c=nn.Linear(h*2,k*4);self.p=nn.Linear(h*2,k*4)
  self.bilinear=nn.Parameter(torch.eye(k).repeat(4,1,1))
  self.bias=nn.Parameter(torch.zeros(4))
 def molecule(self,x,g):
  t=TF.normalize(unpack(x),dim=-1)*40.
  a=self.chem(torch.cat([t.flatten(1),g],dim=1))
  y=self.c(a).reshape(len(x),4,self.k).transpose(0,1)
  return TF.normalize(torch.bmm(y,self.bilinear).float(),dim=-1)
 def protein(self,v,mask):
  return TF.normalize(self.p(self.prot(v,mask)).reshape(len(v),4,self.k).transpose(0,1).float(),dim=-1)
 def score(self,u,p):
  o=torch.bmm(u,p.transpose(1,2)).float()
  return o[0]*26,o[1]*14+self.bias[1],o[2]*18,o[3]*11+self.bias[3]
def setup(cfg,p):
 with torch.no_grad():
  v,mask,dims=descriptor_blocks(p,cfg['variant'])
  net=CrossModel(dims,cfg['width'],cfg['dim'],cfg['drop']).cuda()
  features=torch.tensor(v,device='cuda');available=torch.tensor(mask,device='cuda')
 return net,features,available,dims
def fit_cross(p,cfg,dest,smoke=False):
 seed=cfg['seed'];torch.manual_seed(seed);np.random.seed(seed);rng=np.random.default_rng(seed)
 net,f,mask,dims=setup(cfg,p);ta,extra,tb,u=bank(p,'cuda')
 ok=approved_obs(p);q=p['x'][ok];t=p['target'][ok];d,inv,cnt=np.unique(t,return_inverse=True,return_counts=True);inv=inv.ravel()
 wg=(cnt[inv]+16.)**(-cfg['balance']);wg=np.clip(wg/wg.mean(),.03,10.)
 batches=math.ceil(len(q)/cfg['batch'])
 pp=contrast_cells(p,cfg['group']);pair_n=cfg['pair_n']
 take=lambda v,dt:torch.as_tensor(v,dtype=dt,device='cuda')
 idx=take(q,torch.long);target=take(inv,torch.long);label=take(p['label'][ok],torch.float32);weights=take(wg,torch.float32)
 voc=take(d,torch.long);look=torch.full((p['n'],),-1,device='cuda',dtype=torch.long);look[voc]=torch.arange(len(voc),device='cuda')
 tr=take(np.where(np.isfinite(p['px'][ok]),(p['px'][ok]-6.0).clip(-3,3),p['label'][ok]*2.-1.),torch.float32)
 tok=hashlib.sha256((json.dumps(cfg,sort_keys=True)+str(dims)+groupcheck(p)).encode()).hexdigest()
 opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=.016,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['lr'],pct_start=.10,total_steps=batches*cfg['epochs'],div_factor=6.,final_div_factor=90)
 snap=dest/'resume.pt';start=0;history=[]
 if snap.is_file():
  v=torch.load(snap,weights_only=True,map_location='cuda');assert v['token']==tok
  net.load_state_dict(v['state']);opt.load_state_dict(v['optim']);sched.load_state_dict(v['sched']);history=v['history'];start=v['epoch']
  torch.cuda.set_rng_state(v['cuda'].cpu());rng.bit_generator.state=json.loads(v['rng']);del v
 stamp('modal fit',cfg,p['name'],'donors',len(d),'measured',len(q),'matched',len(pp['cells']),sum(x.numel()for x in net.parameters()),dims)
 dtype=precision('cuda')
 for epoch in range(start,cfg['epochs']):
  t0=time.time();net.train();perm=torch.randperm(len(idx),device='cuda')
  couples=take(sampled_pairs(pp,batches*pair_n,rng),torch.long).reshape(batches,pair_n,3)
  tab=torch.zeros(6,device='cuda')
  for step in range(batches):
   b=perm[step*cfg['batch']:(step+1)*cfg['batch']]
   m=idx[b];t=target[b];y=label[b];w=weights[b];ii=torch.arange(len(b),device='cuda')
   pos,neg,tg=couples[step].unbind(1);prot=look[tg]
   qry=torch.cat((m,pos,neg));opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=dtype):
    vv=net.protein(f[voc],mask[voc]);zz=net.molecule(ta[qry],extra[qry])
    ag,ac,ne,dose=net.score(zz[:,:len(m)],vv)
   made=zz[:,len(m):len(m)+pair_n]-zz[:,len(m)+pair_n:]
   l=((made*vv[:,prot]).sum(-1))
   # Unmeasured are alternatives in the allocation likelihood only.
   lr=(TF.cross_entropy(ag,t,reduction='none',label_smoothing=.018)*(.05+.95*y)*w).mean()
   binary=(TF.binary_cross_entropy_with_logits(ac[ii,t],y,reduction='none')*(1.55-.81*y)*w).mean()
   weak=(TF.cross_entropy(ne,t,reduction='none',label_smoothing=.018)*(1-y)*w).mean()
   amp=(TF.smooth_l1_loss(dose[ii,t],tr[b],reduction='none')*w).mean()
   within=TF.softplus(-8*l[1]-4*l[3]).mean()
   loss=lr+cfg['response']*binary+cfg['pair']*within+.50*weak+.25*amp
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.3);opt.step();sched.step()
   tab+=torch.stack((loss,lr,binary,weak,within,amp)).detach()
   if smoke and step==4:break
  record=(tab/(step+1)).tolist();assert np.isfinite(record).all()
  row0=dict(epoch=epoch+1,seconds=time.time()-t0,loss=record[0],allocation=record[1],bce=record[2],weak=record[3],within=record[4],magnitude=record[5])
  history.append(row0);stamp('epoch',epoch+1,'BCE',round(record[2],4),'within',round(record[4],4),'sec',round(row0['seconds'],2))
  if (epoch+1)%4==0 or epoch+1==cfg['epochs'] or smoke:
   rec=dict(cfg=cfg,epoch=epoch+1,state=net.state_dict(),token=tok,dims=dims,history=history)
   if not smoke:rawsave(snap,dict(**rec,optim=opt.state_dict(),sched=sched.state_dict(),cuda=torch.cuda.get_rng_state(),rng=json.dumps(rng.bit_generator.state)))
   table(dest/'history.tsv',history)
   if epoch+1 in cfg['keep'] or epoch+1==cfg['epochs']or smoke:
    rawsave(dest/('model.pt'if epoch+1==cfg['epochs']else f'epoch_{epoch+1}.pt'),rec)
  if smoke:break
 return net,f,mask,ta,extra,tb,u

def ensure_compatible(p,pp):
 assert all(np.array_equal(p[k],pp[k])for k in ('tr','x','target','label','lig'))
@torch.no_grad()
def retrieve_cross(p,pack,path,tag):
 net,f,mask,ta,extra,tb,u=pack;net.eval()
 device=tb.device;dtype=precision(device)
 with torch.autocast('cuda',dtype=dtype):
  vec=torch.cat([net.protein(f[k:k+2048],mask[k:k+2048])for k in range(0,len(mask),2048)],1)
 def calculate(bits,extra):
  with torch.autocast('cuda',dtype=dtype):
   q=net.molecule(bits,extra)
   a,b,w,px=net.score(q,vec)
  # Three endpoints: association retrieval, measured activity conditional on assay, and sufficient evidence of a positive.
  c=b*.72+px*.44
  s=a+1.25*TF.logsigmoid(c)-.12*w
  return a,c,s,w
 # Estimate protein-specific response location/scale on ADMISSIBLE reference molecules only, not test pockets.
 # Reference sample is deterministic and recorded.
 pool=np.unique(p['x'][approved_obs(p)])
 idx=np.random.default_rng(319).choice(pool,1536,replace=False)
 stats=torch.zeros((3,2,p['n']),device=device)
 for block in np.array_split(idx,6):
  for j,g in enumerate(calculate(ta[block],extra[block])[:3]):
   stats[j,0]+=g.sum(0)
   stats[j,1]+=(g*g).sum(0)
 mu=stats[:,0]/len(idx)
 sd=(stats[:,1]/len(idx)-mu*mu).clamp_min(.09).sqrt()
 norm=path/(tag+'_normalization.npz')
 save(norm,mean=mu.cpu().numpy(),sd=sd.cpu().numpy(),idx=idx)
 names=['assoc','measured','paired','relative','balanced']
 collectors={k:Collector(p,tag+'_'+k)for k in names}
 for lo in range(0,len(tb),512):
  a,b,c,w=calculate(tb[lo:lo+512],u[lo:lo+512])
  relative=(c-mu[2])/sd[2]
  balanced=.55*(a-mu[0])/sd[0]+.35*(b-mu[1])/sd[1]+.10*c
  for k,g in zip(names,[a,b,c,relative,balanced]):collectors[k].add(lo,g)
 return [s.finish(path) for s in collectors.values()],norm
def cfg_for(v,seed,scale=1.0,budget=36):
 return dict(variant=v,seed=int(seed),epochs=budget,batch=1536,width=224,dim=128,balance=.28,drop=.22,lr=.00125,group='assay_group',response=1.6,pair=1.45*scale,pair_n=384,keep=[12,24])
def run_cross(name,cfg,tag,smoke=False):
 p=panel(name)
 nm=tag+'_'+name;root=M/'modal'/nm;rec=J/(nm+'.json')
 if rec.exists()and not smoke:
  c=verified(nm);assert c['cfg']==cfg and c['source_sha']==groupcheck(p)
  stamp('verified',nm);return
 stamp('fit',name,tag,summary(p),torch.cuda.get_device_name())
 pack=fit_cross(p,cfg,root,smoke)
 subs=[name]+(['offaxis_natural','offaxis_c34_clean']if name=='offaxis' else [])
 paths=[];metrics=[]
 for sub in subs:
  pp=p
  if sub!=name:
   pp=panel(sub);ensure_compatible(p,pp)
   b,u=bank(pp,'cuda',True);pack=(*pack[:5],b,u)
  preds,params=retrieve_cross(pp,pack,O/'modal'/sub,tag);paths.append(params)
  for path,row in preds:paths.append(path);metrics.append(row)
 f=F/'modal'/(nm+'.tsv');table(f,metrics)
 if not smoke:
  paths.extend([f,root/'model.pt',root/'history.tsv',*sorted(root.glob('epoch_*.pt'))])
  done(nm,paths,**summary(p),cfg=cfg,strict_train=int(approved_obs(p).sum()),peak=torch.cuda.max_memory_allocated())
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--variant',default='early');parser.add_argument('--epochs',type=int,default=36)
 parser.add_argument('--seed',type=int,default=59183);parser.add_argument('--panels',default='offaxis,prot0,family1,offaxis_bdb')
 parser.add_argument('--scale',type=float,default=1.0);parser.add_argument('--tag');parser.add_argument('--smoke',action='store_true')
 parser.add_argument('--batch',type=int,default=1536);parser.add_argument('--width',type=int,default=224);parser.add_argument('--pair_n',type=int,default=384)
 args=parser.parse_args();assert torch.cuda.is_available()
 torch.set_float32_matmul_precision('high')
 c=cfg_for(args.variant,args.seed,args.scale,args.epochs);c.update(width=args.width,batch=args.batch,pair_n=args.pair_n)
 tag=args.tag or 'm_'+args.variant+'_'+str(args.seed)
 assert not args.smoke or tag.startswith('smoke')
 run_cross(args.panels.split(',')[SLOT-1],c,tag,args.smoke)
