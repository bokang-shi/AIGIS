"""Study- and chemistry-held retrieval teachers for the direct-bank contest.
Any downstream learning must use the out-of-fold forecasts for historical rows.
No late ligand inputs, outcomes, cohort identifiers or splits enter this fit.
"""
from paths18 import *
from offer_folds18 import REF,N
from offer_network18 import Offer,criterion
from cross_inputs18 import pairs,protein,reference,history,active_bank,unpackbits,FPIN,GUARD
import argparse,gc,torch,shutil
FOLDS='edc0139184e9fb63d5fe1adc2566b4d2897b7031c2903ee6d0216889ff5e801d'
MODES=('coupled','aligned','tail','finger','graph','measured','transfer')
BASE=91153
def paths(mode,fold,seed):
 key=mode+'_'+str(seed)+'_'+str(fold)
 root=M/'offer'/key
 return 'offer_'+key,root,F/'offer'/(key+'.tsv')
def partition():
 root=R if LOCAL else R/'workstation'
 f=root/'publication/results/offer/partition.npz'
 assert sha(f)==FOLDS
 x=read(f);assert str(x['reference'])==REF and x['allowed'].shape==(N,238471)
 assert x['fold'].min()==0 and x['fold'].max()==N-1
 assert not x['allowed'][x['fold'],x['origin']].any()
 return x
def architecture(mode):
 return dict(v=mode,width=160,token=192,drop=.26 if mode not in ('tail','finger')else .31,n=1593)
def source():
 return {k:sha(Path(__file__).with_name(k+'.py'))for k in ['offer_train18','offer_network18','offer_folds18',
   'cross_inputs18','role_history18','ligand_context18','series_common18']}
def store(f,**items):
 t=tmp(f);torch.save(items,t);t.replace(f)
def restore(f):return torch.load(f,map_location='cpu',weights_only=True)
def observations(dev):
 h=history();a=partition()
 idx=R/'publication/results/episodes/donors/reference.npz'
 assert sha(idx)==REF and np.array_equal(read(idx,'index')['index'],h['index'])
 known=np.flatnonzero(active_bank());assert len(known)==1593
 p,*_,info=pairs(BASE,False)
 q,t=[torch.as_tensor(p[k],device=dev)for k in ('q','t')]
 n=len(h['index']);width=len(known)
 sign=torch.full((n,width),-1,dtype=torch.int8,device=dev)
 px=torch.full((n,width),float('nan'),dtype=torch.float16,device=dev)
 sign[q,t]=torch.as_tensor(p['y'],device=dev,dtype=torch.int8)
 px[q,t]=torch.as_tensor(p['px'],device=dev,dtype=torch.float16)
 ok=np.bincount(p['q'],minlength=n)>0
 stamp('measured',info['training'],'molecules',int(ok.sum()),'unsupported',int((~ok).sum()))
 return a,known,p['q'],p['t'],ok,sign,px
def expose(fold,a,q,t,ok):
 keep=(a['allowed'][fold] if fold<N else np.ones_like(ok))&ok
 source=np.flatnonzero(keep)
 if fold<N:assert not keep[a['origin'][a['fold']==fold]].any()
 used=keep[q]
 counts=np.bincount(t[used],minlength=1593)
 observed=dict(ligands=int(keep.sum()),pairs=int(used.sum()),supported=int((counts>0).sum()),
    queries=0 if fold==N else int((a['fold']==fold).sum()))
 return source,counts,observed
def anatomy(dev,known):
 data,k,digest=protein(dev);assert np.array_equal(known,k.cpu().numpy())
 v=data[0][k];m=data[1][k];assert m.any(1).all()
 return (v,m),digest
def clip(value):
 return round(float(value),4)
def fit(mode,fold,raw,x,bits,receptor,digest,opts):
 seed=opts.seed
 tag,root,report=paths(mode,fold,seed);probe=opts.probe
 if (J/(tag+'.json')).is_file()and not probe:verified(tag);return
 dev=x.device
 a,known,q,t,ok,sign,px=raw
 samples,hist,stats=expose(fold,a,q,t,ok)
 seen=torch.as_tensor(hist,device=dev);permitted=seen>0
 eligible=torch.as_tensor(samples,device=dev)
 epochs=2 if probe else opts.epochs
 frames=[epochs]if probe else sorted(set([epochs,min(6,epochs)]))
 wiring=architecture(mode)
 meta=dict(training=GUARD,axis=hashlib.sha256(known.astype('<i4').tobytes()).hexdigest(),
   x=FPIN,source=source(),seed=seed,split=FOLDS,details=stats,fold=fold,epochs=epochs,keep=frames,setup=wiring,
   batch=opts.batch,receptors=digest if mode in ('aligned','transfer')else {},device=str(dev),torch=str(torch.__version__))
 torch.manual_seed(seed+fold*1987);model=Offer(**wiring).to(dev)
 lr=.00135;optimizer=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.97),fused=dev.type=='cuda',weight_decay=.034)
 steps=math.ceil(len(samples)/opts.batch)
 sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=lr,epochs=epochs,steps_per_epoch=steps,pct_start=.115,
  div_factor=13.,final_div_factor=25.)
 # Every committed fit includes both selected checkpoints. One recovery
 # slot per fitting process can then be reused by the next fold.
 resume=M/'offer'/('resume_'+mode+'_'+str(seed)+'.pt')
 trace=[]
 if resume.exists()and not probe:
  ck=restore(resume)
  if ck['meta']['fold']==fold:
   assert meta==ck['meta'];trace=ck['trace'];model.load_state_dict(ck['state'])
   optimizer.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['schedule'])
  else:
   other=paths(mode,ck['meta']['fold'],seed)[0]
   assert (J/(other+'.json')).is_file(),'use the same incomplete fold to restart'
  del ck
 stamp(tag,'start',stats,'completed',len(trace))
 for e in range(len(trace)+1,epochs+1):
  tic=time.time();model.train();torch.manual_seed(seed+fold*7853+103*e)
  perm=eligible[torch.randperm(len(eligible),device=dev)];trail=[]
  for step,ix in enumerate(perm.split(opts.batch)):
   if probe and step==7:break
   optimizer.zero_grad(set_to_none=True)
   with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
    scores=model(x[ix],unpackbits(bits[ix]),receptor)
   loss,parts=criterion(scores,sign[ix],px[ix].float(),permitted,seen,mode)
   loss.backward()
   gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.95)
   optimizer.step();sched.step();trail.append(torch.cat((parts,gn.reshape(1))))
  stats0=torch.stack(trail).mean(0).cpu().numpy()
  assert np.isfinite(stats0).all()
  record=dict(epoch=e,seconds=time.time()-tic,lr=sched.get_last_lr()[0],
   **dict(zip(['loss','observed','credit','sign','strength','opposition','first','grad'],map(float,stats0))))
  stamp(tag,e,'loss',clip(stats0[0]),'top',clip(stats0[-2]),'sec',clip(record['seconds']),'MiB',int(torch.cuda.max_memory_allocated()/2**20))
  trace.append(record)
  if not probe:
   if e in frames:store(root/f'e{e}.pt',meta=meta,epoch=e,state=model.state_dict(),counts=seen)
   store(resume,meta=meta,trace=trace,state=model.state_dict(),optimizer=optimizer.state_dict(),schedule=sched.state_dict())
   table(report,trace)
 with torch.no_grad():
  model.eval();u=eligible[[0,4,8,8,15,1024]]
  if not probe:
   z=restore(root/f'e{epochs}.pt')
   assert z['meta']==meta and torch.equal(z['counts'],seen.cpu())
   for k,v in model.state_dict().items():assert torch.equal(z['state'][k],v.cpu())
  for p in model(x[u],unpackbits(bits[u]),receptor):
   assert torch.isfinite(p).all()
   torch.testing.assert_close(p[2],p[3],atol=.00015,rtol=.0002)
 if not probe:done(tag,[report,*[root/f'e{e}.pt'for e in frames]],spec=meta)
def main():
 opt=argparse.ArgumentParser()
 opt.add_argument('modes',nargs='+',choices=MODES);opt.add_argument('--folds',nargs='+',type=int)
 opt.add_argument('--epochs',type=int,default=15);opt.add_argument('--seed',type=int,default=BASE)
 opt.add_argument('--probe',action='store_true');opt.add_argument('--batch',type=int,default=1440)
 args=opt.parse_args()
 assert SCOPE=='publication'and LOCAL and args.epochs>=6
 assert shutil.disk_usage(R).free>7*2**30
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_per_process_memory_fraction(.66)
 torch.backends.cuda.matmul.allow_tf32=False
 dev=torch.device('cuda')
 part=observations(dev)
 use_bio=bool(set(args.modes)&{'aligned','transfer'})
 b,d=anatomy(dev,part[1])if use_bio else (None,{})
 x,bits=reference(dev)
 gc.collect();torch.cuda.empty_cache()
 for mode in args.modes:
  for fold in args.folds or [N,*range(N)]:
   assert 0<=fold<=N
   fit(mode,fold,part,x,bits,b,d,args)
   gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
