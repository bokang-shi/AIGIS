"""Same six frozen ballots and rank fusion as the training-time cross fits."""
import torch
import torch.nn.functional as fn
PRIMARY=64;DEPTH=48;BLOCK=256
def unpackbits(x):
 shifts=torch.arange(7,-1,-1,dtype=torch.uint8,device=x.device)
 return ((x[...,None]>>shifts)&1).reshape(len(x),5,2048).float()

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
