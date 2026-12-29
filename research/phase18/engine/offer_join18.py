"""Collect out-of-study neural proposals on top of exact max-similarity fields.
Every chemistry teacher excludes each training query from its gradient updates.
No label or measurement lookup occurs in generation of any development slate.
"""
from offer_train18 import *
from field_data18 import records,EPOCHS
from cross_inputs18 import molecules as late_bank
import torch.nn.functional as fn
PRIMARY=64;DEPTH=48;BLOCK=256
TRIO=('coupled','aligned','tail')
ITERATIONS=(6,15)
def columns(modes):
 return [m+'_'+str(t)+'_'+k for m in modes for t in ITERATIONS for k in ('logobs','sign','strength')]+['teacher_count']
def load_pack(modes,fold,known,bundle,versions,dev,seed=BASE):
 authority={};models=[];counts=None
 for style in modes:
  tag,folder,report=paths(style,fold,seed)
  receipt=verified(tag)
  meta=receipt['spec']
  assert meta['fold']==fold and meta['training']==GUARD and meta['split']==FOLDS
  assert meta['x']==FPIN and meta['source']==source() and meta['setup']==architecture(style)
  assert meta['axis']==hashlib.sha256(known.astype('<i4').tobytes()).hexdigest()
  if meta['receptors']:assert meta['receptors']==versions
  for t in ITERATIONS:
   f=folder/f'e{t}.pt';ck=restore(f)
   assert ck['meta']==meta and ck['epoch']==t
   if counts is None:counts=ck['counts'].to(dev)
   assert torch.equal(counts.cpu(),ck['counts'])
   model=Offer(**meta['setup'])
   model.load_state_dict(ck['state']);model=model.eval().to(dev)
   models.append((model,model.target(bundle)));del ck
  authority[tag]=sha(J/(tag+'.json'))
 assert int((counts>0).sum())>=1300
 inv=torch.full((20429,),-1,dtype=torch.int64,device=dev)
 axis=torch.as_tensor(known,device=dev);inv[axis]=torch.arange(len(axis),device=dev)
 return (models,counts,axis,inv),authority
def score(x,bits,baseline,state):
 n=len(x);models,counts,axis,inv=state
 assert len(baseline)==n and baseline.shape[1]==PRIMARY
 keep=counts>0
 raw=unpackbits(bits)
 parts=[];offers=[];assay=[];old=inv[baseline.long()]
 assert (old>=0).all()
 for net,p in models:
  m=net.query(x,raw)
  obs,act,amount=net.decode(m,p)
  value=fn.log_softmax(obs.masked_fill(~keep,-1.e4),dim=1)
  prop=value+fn.logsigmoid(act+.14*amount)
  parts.extend((value.clamp_min(-35),act.masked_fill(~keep,0.),amount.masked_fill(~keep,0.)))
  offers.append(prop);assay.append(value)
 # Each source gets an equal shot even when its numerical scale differs.
 # Reduce the support bias of a separate consensus ballot.
 field=torch.stack(offers)
 consensus=field.mean(0)
 others=torch.stack(assay).mean(0)
 channels=[consensus,others,consensus-.43*counts.float().log1p()[None],*offers]
 # Remove all primary choices before the first rank. No forced positives.
 ballots=[]
 for a in channels:
  tmp=a.clone();tmp.scatter_(1,old,-1.e5)
  ballots.append(torch.argsort(tmp,dim=1,descending=True,stable=True)[:,:DEPTH])
 votes=torch.stack(ballots,2).flatten(1)
 idx=votes.argsort(dim=1,stable=True)
 z=votes.gather(1,idx)
 first=torch.ones_like(z,dtype=torch.bool);first[:,1:]=z[:,1:]!=z[:,:-1]
 mask=torch.zeros_like(first).scatter_(1,idx,first)
 added=votes[mask&(mask.cumsum(1)<=DEPTH)].reshape(n,DEPTH)
 assert keep[added].all()
 pool=torch.cat([old,added],1)
 assert torch.all(pool.sort(1).values.diff(dim=1)>0)
 dynamic=[a.gather(1,pool)for a in parts]+[counts[pool].float().log1p()]
 evidence=torch.stack(dynamic,2)
 assert torch.isfinite(evidence).all()
 return axis[pool].short(),evidence.half()
def predict(state,ix,target,data):
 rows=[];stats=[];x,bits=data
 def build(i):
  # Fixed batch shape keeps singleton and last-batch arithmetic consistent.
  indices=torch.as_tensor(ix[i],device=x.device).long()
  base=torch.as_tensor(target[i],device=x.device)
  return score(x[indices],bits[indices],base,state)
 for start in range(0,len(ix),BLOCK):
  n=min(BLOCK,len(ix)-start)
  seq=np.minimum(np.arange(start,start+BLOCK),len(ix)-1)
  ids,values=build(seq)
  rows.append(ids[:n].cpu().numpy());stats.append(values[:n].cpu().numpy())
  if start==0:
   cols=np.array([0,n-1,n//2,0,n-1])
   back=build(np.resize(seq[cols],BLOCK))
   for z,y in zip((ids,values),back):
    torch.testing.assert_close(z[cols],y[:len(cols)],rtol=0.,atol=0.)
 ids=np.concatenate(rows)
 assert np.array_equal(ids[:,:PRIMARY],target)
 return ids,np.concatenate(stats)
def base(name,fold,split):
 # Preserve the exact saved first 64. Discard all other fields at this step.
 z=O/'offer/first'/(name+'.npz')
 tag='offer_primary_'+name
 if not (J/(tag+'.json')).exists():
  ids=[];origin=[]
  for a,b in records(name):
   ids.append(b['ids']);origin.append(b['origin'])
  save(z,ids=np.concatenate(ids),origin=np.concatenate(origin))
  done(tag,[z],pins=sha(Path(__file__).with_name('field_sources18.json')))
 rec=verified(tag)
 assert rec['pins']==sha(Path(__file__).with_name('field_sources18.json'))
 x=read(z);n=EPOCHS[name];assert x['ids'].shape==(n,PRIMARY)
 if name=='training':
  assert fold<N and np.array_equal(x['origin'],split['origin'])
  rows=np.flatnonzero(split['fold']==fold)
  assert not split['allowed'][fold,x['origin'][rows]].any()
 else:
  rows=np.arange(n)
  assert fold==N and np.array_equal(x['origin'],rows)
 return rows,x['origin'][rows],x['ids'][rows],sha(z)
def title(name,split,tag):
 out=O/'offer/slates'/tag/(name+'_'+str(split)+'.npz')
 return 'offer_slate_'+tag+'_'+name+'_'+str(split),out
@torch.inference_mode()
def run(args):
 assert LOCAL and SCOPE=='publication'
 modes=args.modes;tag='_'.join(modes)
 dev='cuda';torch.set_num_threads(2);torch.set_num_interop_threads(1)
 torch.cuda.set_per_process_memory_fraction(.69);torch.backends.cuda.matmul.allow_tf32=False
 known=np.flatnonzero(active_bank());assert len(known)==1593
 bio,digest=anatomy(dev,known)if set(modes)&{'aligned','transfer'}else(None,{})
 split=partition();data=None
 for fold in args.folds:
  state,authority=load_pack(modes,fold,known,bio,digest,dev)
  for name in (['offaxis','supported_late']if fold==N else ['training']):
   key,path=title(name,fold,tag)
   if not args.probe and (J/(key+'.json')).exists():
    rec=verified(key);assert rec['teachers']==authority;continue
   if shutil.disk_usage(R).free<6.8*2**30:raise OSError('preserve development space')
   tic=time.time();idx,origin,ids,prior=base(name,fold,split)
   if args.probe:idx,origin,ids=idx[:1213],origin[:1213],ids[:1213]
   if name=='training':
    if data is None:data=reference(dev)
    bank=data
   else:bank=late_bank(name,dev)
   nominees,evidence=predict(state,origin,ids,bank)
   feats=columns(modes)
   assert evidence.shape==(len(ids),PRIMARY+DEPTH,len(feats))
   missing=int((evidence[:,:PRIMARY,-1]==0).sum())
   assert evidence[:,PRIMARY:,-1].min()>0
   if not args.probe:
    # Writing several small arrays limits temporary memory without
    # introducing a global sort or an untracked external cache.
    p=tmp(path)
    with p.open('wb')as stream:
     np.savez_compressed(stream,index=idx.astype('i4'),origin=origin.astype('i4'),ids=nominees,features=evidence,columns=np.array(feats))
    p.replace(path)
    done(key,[path],source=sha(Path(__file__)),primary=prior,teachers=authority,partition=FOLDS,slots=DEPTH,items=len(idx),missing=missing)
   stamp(key,len(idx),missing,'s',round(time.time()-tic,2),'MiB',int(torch.cuda.max_memory_allocated()/2**20))
   del nominees,evidence,bank;gc.collect()
  del state;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true')
 p.add_argument('--modes',nargs='+',choices=MODES,default=list(TRIO));p.add_argument('--folds',type=int,nargs='+',default=[N,*range(N)])
 run(p.parse_args())
