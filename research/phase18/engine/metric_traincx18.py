"""Independent CX3 ablations, fresh seeds and matched active-vs-weak controls."""
from metric_learn18 import *
from metric_evaluate18 import decision,selectivity
from metric_light18 import population,performance
from metric_network18 import *
from paths18 import *
import gc
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
assert not LOCAL and SCOPE=='publication'
ORIGINAL=R/'workstation'
SEALED='89ca536f9cd1da81a1c79d9fe3fd71df728b1ebc8f325c92772ca0af33c0a7f2'
COMPARISONS=(('fingerprint',77169),('isotropic',77169),('hybrid',77169),
   ('consensus',53173),('attention',53173),('selectivity',53173),
   ('consensus',21169),('attention',21169),('selectivity',21169),('consensus',77169))
def material():
 f=ORIGINAL/'publication/journal/metric_overlap.json';assert sha(f)==SEALED
 a=load(f);assert a['training']==PIN
 return a
def recipe_x(name,seed):
 assert name in SPEC
 return dict(mode=name,seed=seed,weak=.00 if name=='selectivity'else .18,sign=2.6 if name=='selectivity'else 1.1,
    epochs=9,lr=.002,wd=.027,batch=512,
    architecture=dict(width=96,attention=name=='attention',views=dict(fingerprint=[0],isotropic=[1],hybrid=[2]).get(name,[0,1,2])),
    source={x:sha(Path(__file__).with_name(x+'.py'))for x in ('metric_learn18','metric_network18','role_data18')},
    manifest=SEALED,experimental_worker=sha(Path(__file__)))
def data(name,report,device,views,quick=False):
 bag=collections.defaultdict(list)
 train=name=='training';root=ORIGINAL/'publication/results/metric'/DATA/name
 files={k.replace(chr(92),'/'):v for k,v in report['files'].items()}
 for f in sorted(root.glob('m*.npz')):
  if not f.name[1:-4].isdigit():continue
  assert sha(f)==files[f.relative_to(ORIGINAL).as_posix()]
  z=read(f);assert str(z['metric'])==PIN and str(z['code'])==report['code']
  ids=torch.as_tensor(z['ids'],device=device).int()
  feats=torch.as_tensor(z['features'],device=device)
  views_ok=torch.as_tensor([j in views for j in range(3)],device=device)
  ids=ids.masked_fill(~views_ok[None,:,None],-1);feats[:,~views_ok]=0.
  assert torch.isfinite(feats).all() and ids.shape[1:]==(3,20)
  u,idx,n=match(ids)
  for k,t in dict(ids=u.int(),address=idx,origin=torch.as_tensor(z['origin'],device=device).int(),features=feats,pre=n).items():
   bag[k].append(t)
  if quick:break
 assert bag
 z={k:torch.cat(v)for k,v in bag.items()};del bag
 n=len(z['ids']);valid=z['ids']>=0
 z['valid']=valid;assert valid.any(1).all()
 if not quick:assert n==dict(training=213310,offaxis=2951,supported_late=45119)[name]
 origin=z['origin'].cpu().numpy()
 assert (np.diff(origin)>0).all()
 if train:
  h=history();q,t,y,sort,grade=targets(h,origin)
  ids=z['ids'].cpu().numpy()
  target=np.full_like(ids,-1,dtype='i1')
  for i in range(0,n,8192):
   x=ids[i:i+8192];keys=(i+np.arange(len(x),dtype='i8'))[:,None]*20429+x
   j=np.searchsorted(sort,keys).clip(0,len(sort)-1)
   target[i:i+len(x)]=np.where((sort[j]==keys)&(x>=0),grade[j],-1)
  assert not ((target>=0)&(ids<0)).any()
  z['truth']=torch.as_tensor(target,device=device)
  # Query-level task for determining if any candidate is recoverable.
  outcome=np.column_stack(((target==1).any(1),(target>=0).any(1),(target==0).any(1))).astype('f')
  z['outcome']=torch.as_tensor(outcome,device=device)
  stamp('truth',int((target==1).sum()),int((target==0).sum()),'accepted active fraction',round(float(outcome[:,0].mean()),4))
 else:assert np.array_equal(origin,np.arange(n))
 stamp(name,n,'mean proposals',round(z['pre'].float().mean().item(),2),'trimmed',int((z['pre']>WIDTH).sum()))
 return z
def features(z,ix):return z['features'][ix],z['address'][ix],z['valid'][ix]
@torch.no_grad()
def predict(model,z):
 model.eval()
 ix=torch.arange(len(z['valid']),device=z['ids'].device)
 p=[model(*features(z,j))for j in ix.split(512)]
 h,q=map(torch.cat,zip(*p))
 assert h.isfinite().all()and q.isfinite().all()
 for i in [0,19,8,len(ix)-1]:
  a,b=model(*features(z,ix[i:i+1]))
  torch.testing.assert_close(a,h[i:i+1],rtol=.00008,atol=.00009)
  torch.testing.assert_close(b,q[i:i+1],rtol=.00008,atol=.00009)
 return h.half().cpu().numpy(),q.half().cpu().numpy()
def run(mode,seed,device,probe=False):
 assert SCOPE=='publication'and mode in SPEC
 label=mode+'_'+str(seed);tag='dual_metric_'+label;clock=time.time()
 if not probe and (J/(tag+'.json')).is_file():verified(tag);return
 torch.set_num_threads(2);torch.manual_seed(seed)
 if device=='cuda':torch.cuda.set_per_process_memory_fraction(.298);torch.backends.cuda.matmul.allow_tf32=False
 cfg=recipe_x(mode,seed);r=material()
 assert r['training']==PIN and cfg['manifest']==SEALED
 d=data('training',r,device,cfg['architecture']['views'],quick=probe)
 model=Blend(**cfg['architecture']).to(device);n=len(d['ids']);batch=cfg['batch']
 opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=device=='cuda')
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg['lr'],epochs=cfg['epochs'],steps_per_epoch=math.ceil(n/batch),pct_start=.2)
 folder=M/'metric'/label
 resume=folder/'resume.pt';history0=[];checkpoints=[2,5,9]
 if resume.exists()and not probe:
  v=torch.load(resume,map_location=device,weights_only=True);assert v['spec']==cfg
  model.load_state_dict(v['model']);sch.load_state_dict(v['schedule']);opt.load_state_dict(v['optimizer']);history0=v['trace'];del v
 for i in range(len(history0),1 if probe else cfg['epochs']):
  first=time.time();model.train();torch.manual_seed(seed+37*i)
  metrics=[]
  for j in torch.randperm(n,device=device).split(batch):
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
    prediction=model(*features(d,j))
   obj,metrics0=loss(prediction,d['truth'][j],d['valid'][j],d['outcome'][j],cfg)
   obj.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.8)
   opt.step();sch.step();metrics.append(torch.cat((metrics0,norm[None])))
  stats=torch.stack(metrics);assert stats.isfinite().all()
  trace=stats.mean(0).tolist();duration=round(time.time()-first,2)
  stamp(label,i+1,np.round(trace,4),duration);history0.append(dict(epoch=i+1,metrics=trace,seconds=duration))
  if probe:predict(model,d);return
  if i+1 in checkpoints:write_checkpoint(folder/f'epoch{i+1}.pt',model=model.state_dict(),spec=cfg,trace=history0)
  write_checkpoint(resume,model=model.state_dict(),spec=cfg,trace=history0,optimizer=opt.state_dict(),schedule=sch.state_dict())
 del opt,d,sch;gc.collect()
 desc=folder/'description.json'
 write(desc,dict(spec=cfg,history=history0,fields=['total','order','reported','active_credit','weak_credit','sign','selectivity','capture','ranking_contrast','gradient'],
     labels='Only historical observed pairs supervise sign',direct=True))
 files=[desc,resume]+[folder/f'epoch{e}.pt'for e in checkpoints]
 for k in ['offaxis','supported_late']:
  z=data(k,r,device,cfg['architecture']['views'])
  out=dict(ids=z['ids'].short().cpu().numpy(),valid=z['valid'].cpu().numpy(),origin=z['origin'].cpu().numpy())
  for e in checkpoints:
   m=torch.load(folder/f'epoch{e}.pt',map_location=device,weights_only=True)
   assert m['spec']==cfg and len(m['trace'])==e
   model.load_state_dict(m['model'])
   out['pred'+str(e)],out['row'+str(e)]=predict(model,z)
  f=O/'metric'/label/(k+'.npz');save(f,**out)
  files.append(f);del z,out
 done(tag,files,seconds=time.time()-clock,spec=cfg)
def diagnose(label):
 record=verified('dual_metric_'+label)
 key='dual_score_'+label
 if (J/(key+'.json')).exists():verified(key);return
 # Only after all weights and all predictions have a committed receipt.
 name='supported_late';d,mask=population(name)
 src=ORIGINAL/'publication';ref=src/'results/role/cohort_93451/supported_late.npz'
 a=src/'journal/role_rank_cohort_93451.json'
 assert sha(a)=='3e85fa75f08fe380664a42942540f4fe95917859e61d192562bc4e4d775bf159'
 assert sha(ref)=={k.replace(chr(92),'/'):v for k,v in load(a)['files'].items()}[ref.relative_to(ORIGINAL).as_posix()]
 origin=read(ref,'origin')['origin'];p=src/'results/staged/supported_late.npz'
 assert sha(p)=='cda996ed7a55970c22ab65f43fe2a231d7c91d45c6cb45aced221dadc812dd70'
 chem=read(p,'chemical_combined','chemical_sharp','query_origin')
 z=read(O/'metric'/label/(name+'.npz'))
 keep=np.isin(d['q'],origin);assert len(origin)==45100 and d['y'][keep].sum()==43699
 assert np.array_equal(z['origin'],chem['query_origin'])
 ref,ap,valid=performance(d,keep,chem['chemical_combined'])
 assert abs(ref['map10']-.622708799)<1.e-6
 rows=[];measured=[]
 for step in (2,5,9):
  measured.append(dict(epoch=step,**selectivity(d,keep,z['ids'],z['valid'],z['pred'+str(step)])))
 for kind,v in decision(z,chem):
  stats,b,active=performance(d,keep,v)
  assert np.array_equal(active,valid)
  rows.append(dict(model=label,policy=kind,delta=stats['map10']-ref['map10'],**stats))
 table1=F/'metric'/(label+'.tsv');table2=F/'metric'/(label+'_sign.tsv')
 table(table1,rows);table(table2,measured)
 stamp(label,'comparison',max((v['map10'],v['policy'])for v in rows))
 done(key,[table1,table2],training=sha(J/('dual_metric_'+label+'.json')),epoch_count=record['spec']['epochs'],code=sha(Path(__file__)))
if __name__=='__main__':
 mode,seed=COMPARISONS[SLOT-1]
 with threadpool_limits(limits=TH,user_api='blas'):
  run(mode,seed,'cpu')
  diagnose(mode+'_'+str(seed))
