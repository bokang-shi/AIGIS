"""Frozen-input grouped posterior estimates of receptor-specific errors."""
from intercept_core18 import *
import prefix_data18 as preparation

def output(k):return PREF/f'intercept_{k}.npz'
def card(k):return REPORT/f'intercept_{k}.json'
def version_files():
 return {name:sha(HERE/(name+'.py'))for name in
   ('intercept_registry18','intercept_core18','intercept_fit18','prefix_data18','prefix_wire18')}
def weights(groups):
 ids,g,counts=np.unique(groups,return_inverse=True,return_counts=True)
 ix=counts[g.ravel()].astype('d')
 return dict(equal=1./ix,entity=1./np.sqrt(ix),dense=np.ones_like(ix))
def units(safe,feature,k):
 q=feature['q'];tr=feature['train'];g=safe['group'][q]
 assert np.array_equal(safe['fold'][q]!=k,tr)
 assert not np.intersect1d(g[tr],g[~tr]).size
 assert not feature['total'][~tr].any()and not feature['y'][~tr].any()
 t=feature['target'][tr]
 dummy,nomination=shuffles(t,17777+k)
 truth=feature['y'][tr]
 counts=[];coverage=[]
 for y in [np.ones_like(truth,bool),truth!=0,truth>0,truth<0]:
  a=t[y];b=np.broadcast_to(g[tr,None],t.shape)[y].astype('i8')
  touch=np.unique(b*T+a)
  counts.append(np.bincount(a,minlength=T))
  coverage.append(np.bincount(touch%T,minlength=T))
 hits=np.stack(counts)
 docs=np.stack(coverage)
 np.testing.assert_array_equal(nomination,hits[0])
 assert np.all(hits[1]==hits[2]+hits[3])and np.all(docs<=hits)
 return dict(shuffle=dummy,counts=hits,groups=docs,q=q[~tr],ids=feature['ids'][~tr],
       target=feature['target'][~tr],mean=feature['mean'],sd=feature['sd'])
def train(k,raw,header,meta,gaussian,device,quick=False):
 tstart=time.monotonic()
 result=units(meta,raw,k)
 groups=meta['group'][raw['q'][raw['train']]]
 weighted=weights(groups)
 loc=np.flatnonzero(raw['train'])
 if quick:loc=loc[:384]
 te=np.flatnonzero(~raw['train'])
 if quick:te=te[:32]
 target_dim=100 if quick else T
 def tensor(data,dtype):return torch.as_tensor(data,dtype=dtype,device=device)
 def design(ix):return basis(tensor(raw['x'][ix],torch.float32),header['columns'])
 x=design(loc);held=design(te)
 # Every score for a held query is a function of only that molecule, its
 # fixed nominee ordering and the relevant fitted training parameters.
 small=design(te[[19,3,4,19]])
 torch.testing.assert_close(small,held.reshape(len(te),CUT,-1)[[19,3,4,19]].flatten(0,1),atol=0.,rtol=0.)
 tag=tensor(raw['target'][loc].ravel(),torch.long)
 signs=tensor(raw['y'][loc].ravel(),torch.float64)
 total=tensor(raw['total'][loc].clip(1),torch.float64).repeat_interleave(CUT)
 ws={kind:tensor(v[:len(loc)],torch.float64).repeat_interleave(CUT)for kind,v in weighted.items()}
 gauss=gaussian
 if quick:
  # A reduced synthetic graph axis exercises the full solver and line search.
  tag=tag%target_dim
  gauss=biology(torch.as_tensor(np.random.default_rng(42).uniform(size=(target_dim,target_dim,5)),device=device))
  shuffle=shuffles(tag.cpu().numpy(),37,target_dim)[0][0]
 else:shuffle=result['shuffle'][0]
 if not quick:check(device,'receptor setup '+str(k))
 perm=tensor(shuffle,torch.long)
 diagonal=torch.ones(target_dim,dtype=torch.float64,device=device)
 prior={'equal':diagonal,'entity':diagonal,'dense':diagonal,
     'shared':gauss,'rewired':gauss.index_select(0,perm).index_select(1,perm)}
 status={};values=[];params=[];offsets=[];sd=[]
 for task in TARGETS:
  train_mask=signs!=0 if task=='sign'else torch.ones_like(signs,dtype=torch.bool)
  y={'report':(signs!=0).double(),'sign':(signs>0).double(),'mass':(signs>0).double()/total}[task][train_mask]
  design0=x[train_mask];tag0=tag[train_mask]
  w=ws['entity'][train_mask]
  b,info=logistic(design0,y,w)
  base=design0@b
  # No training features are used in the following held inference.
  pred=(held@b).reshape(len(te),CUT)
  torch.testing.assert_close((small@b).reshape(-1,CUT),pred[[19,3,4,19]],rtol=1.e-10,atol=1.e-10)
  params.append(b.cpu().numpy());values.append(pred.cpu().numpy())
  effects=[];uncertainties=[]
  note=dict(chemistry=info,scores={},label_mass=float(y.sum()),examples=len(y),effective=float(w.sum()))
  for key in SCHEMES:
   weight=ws.get(key,ws['entity'])[train_mask]
   v,s,traces=posterior(base,y,weight,tag0,prior[key])
   effects.append(v.cpu().numpy());uncertainties.append(s.cpu().numpy())
   if key in ('entity','equal','dense'):
    unseen=torch.bincount(tag0,minlength=target_dim)==0
    assert (v[unseen].abs()<1.e-9).all()and ((s[unseen]-1.).abs()<1.e-9).all()
   note['scores'][key]=traces
  offsets.append(np.stack(effects));sd.append(np.stack(uncertainties))
  status[task]=note
  del design0
  log('calibrated',k,task,len(y),'events',info['steps'],'steps',round(time.monotonic()-tstart,1),'s')
 result.update(nuisance=np.stack(params),forecast=np.stack(values),posterior=np.stack(offsets),spread=np.stack(sd))
 assert all(np.isfinite(v).all()for v in result.values())
 return result,status
def load_data():
 meta=metadata()
 u,x,records,pins=inputs()
 np.testing.assert_array_equal(meta['safe'],x['safe'])
 np.testing.assert_array_equal(meta['group'],x['groups'])
 np.testing.assert_array_equal(meta['fold'],x['fold'])
 return meta,u,x,records,pins
def run_fit(device,deadline,quick):
 meta,u,x,records,pins=load_data()
 if quick:prec=None
 else:
  # Historical protein-only affinity. The GP uses normalized nearest profiles,
  # with identity preserving independent variation and unit prior variance.
  matrix,names=connections(u)
  assert names[:5]==['seq','esm','family','mf','physical']
  prec=biology(torch.as_tensor(matrix[:,:,:5].copy(),device=device));del matrix
 del u
 for k in ([0]if quick else range(4)):
  if time.time()>deadline:raise TimeoutError('end of GPU slot')
  t0=time.monotonic()
  data,h=prepare(k,x,records)
  proof=json.loads(receipt(k).read_text())
  assert proof['configuration']['components']==h
  if quick:
   out,run=train(k,data,h,meta,None,device,True)
   assert out['forecast'].shape==(len(TARGETS),32,CUT)
   assert out['posterior'].shape==(len(TARGETS),len(SCHEMES),100)
   log('small CPU branch passed',run['report']['effective'])
   return
  cfg=dict(protocol=SYSTEM,fold=k,files=version_files(),role=sha(ROLE),prefix=sha(receipt(k)),history=pins,
   fields=h['columns'],glm_ridge=GLM_LAMBDA,neighbors=NEIGHBORS,controls=REPLICATES,schemes=list(SCHEMES),
   outcomes=list(TARGETS),training=h['train'],held=h['held'],features=h['raw'],prior=digest(prec.cpu().numpy()),
   estimated_on='Development training groups only, square-root weight by group size.',
   comparison='Additional receptor offsets. Same fixed historical channels, nested candidate slates and dates for all heads.')
  if card(k).exists():
   r=json.loads(card(k).read_text());assert r['configuration']==cfg and sha(output(k))==r['files'][output(k).name]
   del data;continue
  result,steps=train(k,data,h,meta,prec,device)
  compressed(output(k),**result)
  check(device,'sealed receptor fit '+str(k))
  done(card(k).stem,[output(k)],configuration=cfg,hash=stamp(cfg),training=steps,
    values={k:digest(v)for k,v in result.items()},device=str(torch.cuda.get_device_name(device)),
    seconds=round(time.monotonic()-t0,2))
  del data,result;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 cli=argparse.ArgumentParser()
 cli.add_argument('--fixture',action='store_true');cli.add_argument('--end')
 args=cli.parse_args()
 torch.set_num_threads(MAXTH);torch.set_num_interop_threads(1)
 if args.fixture:
  run_fit(torch.device('cpu'),float('inf'),True)
 else:
  if not args.end:raise ValueError('authorized UTC cutoff required')
  deadline=datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc).timestamp()-75.
  if deadline-time.time()<180:raise TimeoutError('GPU release')
  device=torch.device('cuda:0')
  torch.cuda.set_per_process_memory_fraction(min(.93,7.2*2**30/torch.cuda.get_device_properties(device).total_memory),device)
  torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
  run_fit(device,deadline,False)
