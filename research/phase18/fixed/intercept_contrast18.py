"""Matched group-aware chemistry, report, sign and choice predictions.
Each role is a separate regularized regression. No receptor ID offsets.
"""
import intercept_fit18 as origin
import intercept_basis18 as matrix
from intercept_core18 import *
from intercept_basis18 import ROUTES,TASKS

def choice(x,y,w):
 # Active or report selection among the same 18 addresses. For the active
 # response, y carries the denominator from all observed actives.
 n,m=y.shape;d=x.shape[1];assert x.shape==(n*m,d)
 assert (y>=0.).all()and (w>0.).all()
 mass=y.sum(1);weight=w*mass;truth=y*w[:,None]
 b=torch.zeros(d,device=x.device,dtype=x.dtype)
 prior=GLM_LAMBDA
 def objective(coef):
  z=(x@coef).reshape(n,m)
  return weight@torch.logsumexp(z,1)-(truth*z).sum()+.5*prior*(coef@coef)
 current=objective(b)
 start=float(current)
 for i in range(36):
  p=(x@b).reshape(n,m).softmax(1)
  weighted=weight[:,None]*p
  grad=x.T@(weighted-truth).flatten()+prior*b
  means=x.reshape(n,m,d)
  means=torch.bmm(p[:,None,:],means)[:,0]
  hessian=x.T@(weighted.reshape(-1,1)*x)
  hessian-=means.T@(weight[:,None]*means)
  hessian.diagonal().add_(prior)
  update=solve_spd(hessian,grad);decrement=update@grad
  if decrement<1.e-12:break
  b,current,_=step_loss(objective,update,decrement,current,b)
 assert current<=start+1.e-7 and decrement<1.e-9
 return b,dict(columns=d,steps=i+1,initial=start,final=float(current),
    gradient=float(grad.abs().max()),decrement=float(decrement),queries=int((mass>0).sum()))
def pair(x,y,w,modifier):
 # Both orientations paired and normalized within the molecule.
 n,m=y.shape;v=x.reshape(n,m,-1)
 triples=torch.nonzero((y[:,:,None]>0)&(y[:,None,:]<0),as_tuple=False)
 idx,plus,minus=triples.T
 counts=torch.bincount(idx,minlength=n)
 assert len(idx)>0
 changes=v[idx,plus]-v[idx,minus]
 mass=w[idx]/counts[idx]
 adj=torch.sqrt(modifier[idx,plus]*modifier[idx,minus]);original=mass.sum()
 mass*=adj;mass*=original/mass.sum()
 features=torch.cat((changes,-changes),axis=0);features[:,0]=1.
 labels=torch.cat((torch.ones_like(mass),torch.zeros_like(mass)))
 coef,note=logistic(features,labels,mass.repeat(2)*.5)
 note.update(queries=int((counts>0).sum()),matched_pairs=int(len(idx)))
 assert abs(float(coef[0]))<1.e-6
 return coef,note
def design(data,columns,arm,device):
 # Equivalent CPU basis used independently at replay, without a fixed
 # GEMM batch size assumption.
 def tensor(x):return torch.as_tensor(x,device=device)
 indices,hinges=matrix.indices(columns,arm)
 raw=tensor(data['x']).index_select(2,tensor(np.array(indices,'i8'))).double()
 if arm=='rotate':
  sh=tensor(data['shuffle'].astype('i8'))
  raw[:,:,54:]=raw[:,:,54:].gather(1,sh[:,:,None].expand(-1,-1,raw.shape[2]-54))
 rank=torch.arange(CUT,device=device)[None,:].expand(len(raw),-1)
 hot=(rank[:,:,None]==torch.arange(CUT-1,device=device))
 v=raw[:,:,hinges]
 return torch.cat([torch.ones_like(raw[:,:,:1]),raw,hot,v.abs(),v*(rank==0)[:,:,None]],2)
def profiles(data,meta,loc,device):
 def tensor(x,dtype=torch.float64):return torch.as_tensor(x,device=device,dtype=dtype)
 groups=meta['group'][data['q'][loc]]
 w=origin.weights(groups)['entity']
 y=data['y'][loc];t=data['target'][loc]
 reported=y!=0
 # For the balance sensitivity, temper measured-target concentration using
 # only training groups contributing measured examples at that receptor.
 keys=np.unique(np.broadcast_to(groups[:,None],t.shape)[reported].astype('i8')*T+t[reported])
 exposed=np.bincount(keys%T,minlength=T)
 factor=(1.+exposed[t].astype('d'))**(-.5)
 return tensor(y),tensor(data['total'][loc].clip(1)),tensor(w),tensor(factor)
def train_model(x,labels,balance=False):
 y,total,wq,modifier=labels;n,m=y.shape
 w=wq[:,None].expand(-1,m)
 if not balance:modifier=torch.ones_like(y)
 weighted=w*modifier
 def scaled(t,a):
  return a*(t.sum()/a.sum())
 event=(y>0).double()
 report=(y!=0).double()
 active=event/total[:,None]
 table={};details={}
 for key in TASKS:
  if key=='duel':
   b,note=pair(x,y,wq,modifier)
  elif key in ('selection','choice'):
   v=report/report.sum(1,keepdim=True).clamp(min=1)if key=='selection'else active
   values=v*modifier
   if balance:values*=((v*w).sum()/(values*w).sum())
   b,note=choice(x,values,wq)
  else:
   use=y!=0 if key=='sign'else torch.ones_like(y,dtype=torch.bool)
   z={'report':report,'sign':event,'mass':active}[key][use]
   weights=scaled(w[use],weighted[use])if balance else w[use]
   b,note=logistic(x[use.ravel()],z,weights)
   note.update(episodes=int(len(z)),weight=float(weights.sum()))
  table[key]=b;details[key]=note
 return torch.stack([table[j]for j in TASKS]),details
def cards(k):return REPORT/f'intercept_roles_{k}.json',PREF/f'intercept_roles_{k}.npz'
def source_files():
 names=('intercept_basis18','intercept_contrast18','intercept_registry18','intercept_fit18','intercept_core18','prefix_data18','prefix_wire18')
 return {name:sha(HERE/(name+'.py'))for name in names}
def test_math():
 torch.manual_seed(192);torch.set_num_threads(1)
 n=127;m=18;d=13
 x=torch.randn(n*m,d,dtype=torch.float64);x[:,0]=1.
 y=torch.randint(-1,2,(n,m)).double()
 w=torch.rand(n,dtype=x.dtype)+.04
 truth=(y>0).double();truth/=truth.sum(1,keepdim=True).clamp(min=1)
 b,note=choice(x,truth,w)
 v=b.clone().requires_grad_()
 objective=(-w[:,None]*truth*((x@v).reshape(n,m).log_softmax(1))).sum()+.5*GLM_LAMBDA*(v@v)
 objective.backward();assert v.grad.abs().max()<1.e-5
 assert abs(b[0])<1.e-6
 p,j=pair(x,y,w,torch.ones_like(y));order=torch.randperm(m)
 xx=x.reshape(n,m,-1)[:,order].reshape(n*m,-1)
 q,a=pair(xx,y[:,order],w,torch.ones_like(y)[:,order])
 torch.testing.assert_close(p,q,atol=1.e-9,rtol=1.e-9)
 log('pair and choice checks',j['matched_pairs'],note['steps'],float(v.grad.abs().max()))
def run_contrast(device,deadline,small=False):
 meta,u,x,records,pins=origin.load_data();del u
 for k in ([0]if small else range(4)):
  start=time.monotonic();proof,path=cards(k)
  if time.time()>=deadline:raise TimeoutError('end of shared GPU slot')
  raw,h=prepare(k,x,records)
  assert json.loads(receipt(k).read_text())['configuration']['components']==h
  prefix=origin.card(k);comp=json.loads(prefix.read_text());p=origin.output(k)
  assert comp['files'][p.name]==sha(p)
  ref=read(p,'q','ids','nuisance','forecast')
  config=dict(approach='Grouped role regression with within-query pair and choice contrasts',fold=k,code=source_files(),
   verification=sha(ROLE),reference=sha(prefix),episodes=pins,panel=sha(receipt(k)),keys=h['columns'],
   queries=h['q'],roles=h['pages'],values=h['raw'],arms=list(ROUTES),heads=list(TASKS),train=h['train'],held=h['held'],
   penalty=GLM_LAMBDA,held_labels=h['held_labels'],protocol='role_effects_1')
  if proof.exists()and not small:
   prev=json.loads(proof.read_text())
   assert prev['configuration']==config and prev['files'][path.name]==sha(path)
   continue
  q=np.flatnonzero(raw['train']);test=np.flatnonzero(~raw['train'])
  np.testing.assert_array_equal(raw['q'][test],ref['q'])
  np.testing.assert_array_equal(raw['ids'][test],ref['ids'])
  if small:
   sub=np.r_[q[:320],test[:17]]
   q=np.arange(320);test=np.arange(320,len(sub))
   raw={j:v[sub] if v.ndim and len(v)==len(raw['q'])else v for j,v in raw.items()}
  train=torch.as_tensor(q,dtype=torch.long,device=device)
  hold=torch.as_tensor(test,dtype=torch.long,device=device)
  labels=profiles(raw,meta,q,device)
  output={j:raw[j][test]for j in ('q','ids','target')}
  output.update(mean=raw['mean'],sd=raw['sd'])
  estimates={};peak=0.
  for method in ROUTES:
   if time.time()>=deadline:raise TimeoutError('end of shared GPU slot')
   design0=design(raw,h['columns'],method,device)
   X=design0.index_select(0,train).flatten(0,1)
   weights,details=train_model(X,labels,method=='balance')
   del X
   predicted=(design0.index_select(0,hold)@weights.T).cpu().numpy()
   coef=weights.cpu().numpy();output[method]=coef
   cpu=matrix.score(raw['x'][test],h['columns'],method,raw['shuffle'][test],coef)
   gap=float(np.max(np.abs(predicted-cpu)))
   assert gap<1.e-8,(k,method,gap)
   primary=0.
   if method=='all'and not small:
    primary=float(np.max(np.abs(ref['forecast']-predicted[:,:,:3].transpose(2,0,1))))
    assert primary<1.e-5,primary
   output['examples_'+method]=predicted[:10]
   estimates[method]=dict(details=details,coefficient=digest(coef),max_error=gap,maximum_reference=primary,
      cpu=digest(matrix.checked(cpu)),held=int(len(cpu)),width=int(coef.shape[1]))
   if not small:
    peak=max(peak,torch.cuda.max_memory_allocated()/2**30)
    assert peak<7.15
   log('roles',k,method,len(cpu),'rows',round(time.monotonic()-start,2),'s',round(peak,2),'GiB')
   del weights,design0,predicted,cpu;gc.collect()
  if small:return
  check(device,'role contrast '+str(k))
  compressed(path,**output)
  done(proof.stem,[path],configuration=config,signature=stamp(config),models=estimates,
      raw={j:digest(v)for j,v in output.items()},peak_gpu=peak,seconds=time.monotonic()-start)
  del raw,ref;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 cli=argparse.ArgumentParser()
 cli.add_argument('--smoke',action='store_true');cli.add_argument('--end')
 args=cli.parse_args()
 torch.set_num_interop_threads(1)
 if args.smoke:
  test_math()
  run_contrast(torch.device('cpu'),float('inf'),True)
 else:
  if not args.end:raise ValueError('UTC release time required')
  deadline=datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc).timestamp()-90.
  if deadline-time.time()<240:raise TimeoutError('GPU release')
  torch.set_num_threads(MAXTH);device=torch.device('cuda:0')
  torch.cuda.set_per_process_memory_fraction(min(.93,7.2*2**30/torch.cuda.get_device_properties(device).total_memory),device)
  torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
  run_contrast(device,deadline)
