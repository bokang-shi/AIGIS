"""Residue-conditional Independent Prediction on an unconstrained reviewed axis.

Historical ligands determine expected scores for each receptor and head.
Inference receives only the five binary fingerprint views and a molecular
vector. No feature is estimated from the incoming compound population.
"""
from local_sequence_fit18 import *
from local_sequence_model18 import RCode
from competition_serve18 import best,pack,concatenate
from torch.nn import functional as func

def create_query(b,f,x):
 device=b.mean.device
 f=torch.as_tensor(f,device=device);x=torch.as_tensor(x,device=device)
 assert f.shape==(len(x),5,256)and x.shape[1]==384 and f.dtype==torch.uint8
 return f,((x.float()-b.mean)/b.sd).clip(-5.,5.)
def history(z,b,size=4096):
 # Flat reference over distinct, permitted, previously assayed chemicals.
 selected=np.random.default_rng(914003).choice(np.unique(z['ligand']),size,replace=False)
 selected.sort()
 return create_query(b,*(np.load(locate('training/'+s+'.npy'),mmap_mode='r')[selected]for s in ('prints','molecule')))
def receptors(net,b,bs=256):
 code=[[]for _ in range(5)]
 for ids in torch.arange(N,device=b.mean.device).split(bs):
  x=net.receptor(b,ids,net.mode)
  for field,v in zip(code,x[:5]):field.append(v)
 return RCode(*(torch.cat(v)for v in code),None,None)
def assay(net,q,r):
 y=net.scores(q,r)
 return y.observed,(y.observed if net.mode=='assays_only'else y.structural),y.regional,y.sign if net.mode!='report'else torch.zeros_like(y.sign)
def calibration(model,r,reference,bs=128):
 f,x=reference
 totals=torch.zeros((3,3,N),device=x.device,dtype=torch.float64)
 for fp,dense in zip(f.split(bs),x.split(bs)):
  q=model.ligand(fp,dense)
  v=torch.stack(assay(model,q,r)[:3])
  totals[0]+=v.sum(1,dtype=torch.float64)
  totals[1]+=v.square().sum(1,dtype=torch.float64)
  totals[2]+=v.exp().sum(1,dtype=torch.float64)
 mean,sq,expected=totals/len(x)
 sd=(sq-mean.square()).clip(min=.7**2).sqrt()
 assert torch.isfinite(totals).all()
 return mean.float(),sd.float(),expected.log().float()
def prepare_engine(net,b,z,reference):
 receptor=receptors(net,b)
 centering=calibration(net,receptor,reference)
 risk=torch.as_tensor(z['risk'],device=b.mean.device)
 prior=torch.zeros(len(risk),device=risk.device)
 n=torch.as_tensor(np.bincount(z['contact_rows'],minlength=len(risk)),device=risk.device)
 if net.mode!='assays_only':prior=.5*(n>0).float()+.35*n.float().log1p()
 return SimpleNamespace(model=net,r=receptor,expected=centering,first=torch.where(risk)[0],
                 direct=torch.where(~risk)[0],prior=prior)
def conditional(net,q,r,ids):
 # Predict response and scaled log potency for the selected positions.
 # Direction embeddings are the only query/target inputs to this head.
 n,k=ids.shape
 if net.mode=='report':return q.direction.new_zeros(n,k,4)
 d=q.direction[:,None].expand(n,k,-1)
 t=r.direction[ids]
 return net.conditional(torch.cat((d,t,d*t),2))
def order(v,k):
 ids=best(v,k)
 return ids,v.gather(1,ids)
def serve(e,fp,dense,depth=32,slate=None):
 """Records exposure-adjusted and unadjusted predictions from the same fit."""
 net=e.model; q=net.ligand(fp,dense)
 event,site,local,sign=assay(net,q,e.r)
 mean,sd,lme=e.expected
 logp=func.logsigmoid(sign)
 # The assay head estimates attention under measurement. The structural
 # head estimates evidence for contact, not a measured activity probability.
 human=event+logp
 shape=site+logp
 adjusted=.60*(event-lme[0])+.40*(site-lme[1])+logp
 normalized=.55*(event-mean[0])/sd[0]+.45*(site-mean[1])/sd[1]+logp
 out={}
 def put(tag,ids,u,translate=None):
  ix=ids if translate is None else translate[ids]
  out[tag+'_ids']=ix.short();out[tag+'_scores']=u
  return ix
 def rank(tag,value,n=10,axis=None):
  return put(tag,*order(value if axis is None else value.index_select(1,axis),n),axis)
 rank('unrestricted',human)
 rank('incidence',event)
 rank('contact',shape)
 rank('centred',adjusted)
 rank('first_event',event,10,e.first)
 rank('first_local',local,10,e.first)
 rank('first_contact',shape,depth,e.first)
 rank('first_calibrated',adjusted,depth,e.first)
 rank('first_z',normalized,10,e.first)
 rank('first_activity',human,depth,e.first)
 rank('known_activity',human,depth,e.direct)
 rank('known_event',event,10,e.direct)
 # A scale-preserving prior for proteins with structural relationships.
 if net.mode=='assays_only':broad=human
 else:broad=.50*human+.35*shape+.15*adjusted+e.prior[None]
 rank('combination',broad)
 ix=rank('first_combination',broad,depth,e.first)
 for tag,idx in [('transfer',ix),('direct',out['known_activity_ids'].long())]:
  raw=conditional(net,q,e.r,idx)
  sign2=sign.gather(1,idx)+.5*raw[:,:,0]
  value=event.gather(1,idx)+func.logsigmoid(sign2)
  # This post-score applies only to the already selected list.
  start=out['first_combination_scores']if tag=='transfer'else out['known_activity_scores']
  fixed=start-logp.gather(1,idx)+func.logsigmoid(sign2)
  final,score=order(fixed,10)
  put(tag+'_conditional',idx.gather(1,final),score)
  out[tag+'_raw']=torch.stack((value,sign2,raw[:,:,1],raw[:,:,2],raw[:,:,3]),2)[:,:16].contiguous()
 if slate is not None:
  out["slate"]=torch.stack([v.gather(1,slate)for v in (event,site,local,sign,adjusted,normalized,broad)],2)
  out["slate_cond"]=conditional(net,q,e.r,slate)
 return out
def check_order(e,features,depth=32):
 device=features[0].device
 idx=torch.as_tensor([7,1,11,5,15,5,3,0],device=device)
 r=torch.as_tensor([3,0,4,6,7,1,2,5],device=device)
 def apply(i):return serve(e,*(x[i]for x in features),depth)
 p=apply(idx);err=0.;diff={}
 for flag,i in [('reverse',r),('singleton',r[:1])]:
  y=apply(idx[i])
  for k,v in y.items():
   if k.endswith('_ids'):
    if not torch.equal(v,p[k][i]):diff[flag+'_'+k]=int((v!=p[k][i]).sum())
   else:err=max(err,float((v-p[k][i]).abs().max()))
 return dict(maximum=err,discrepancies=diff)
def input_panel(name,b):
 assert name in ('offaxis','supported_late')
 # Read only molecular features, in unfiltered source order.
 f=read(locate('eval/'+name+'.npz'),'five')['five']
 x=read(locate('eval/'+name+'_features.npz'),'molecule','valid')
 assert x['valid'].all()and np.isfinite(x['molecule']).all()
 return create_query(b,f,x['molecule'])
def forward(e,inputs,depth=32,bs=128,slate=None):
 xs,vs=inputs
 outputs=[]
 for i,(f,v)in enumerate(zip(xs.split(bs),vs.split(bs))):
  w=None if slate is None else torch.as_tensor(slate[i*bs:(i+1)*bs],device=xs.device).long()
  outputs.append(pack(serve(e,f,v,depth,w)))
 out=concatenate(outputs);assert all(np.isfinite(x).all()for x in out.values())
 return out

