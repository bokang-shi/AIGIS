"""Reconcile a library-enriched nomination with an existing ten-slot order.

Directly supported identities and positions are invariant. Independent and Joint
orders stay distinct. Standardized list inputs already passed the parent screen.
"""
import numpy as np
from joint_panel_policy18 import take,need
from joint_context18 import SCORES,N
CASCADE=('inside','leader','coverage','eligible','consensus','gain','nominee','duo','solo','standard',
         'charge','spare','transfer','reorder','uncertain','early','solid','novel','adaptive','rare','combined','group','back','recruit','verified','reward','order','anchored','conserve','broad_spare','retain','agreement','targeted','offer')
def shuffled(placements):
 return np.argsort(~placements,axis=1,kind='stable')
def rerank(anchor,known,wanted,permit,position=0,admit=False):
 """Move a target through transfer slots, leaving all direct positions intact."""
 unused=~known[anchor]
 ordered=take(anchor,shuffled(unused))
 n=unused.sum(1)
 rank=np.arange(10)[None,:]
 present=(ordered==wanted[:,None])&(rank<n[:,None])
 now=np.where(present.any(1),present.argmax(1),n)
 where=np.broadcast_to(np.asarray(position),len(anchor))
 ok=permit&(n>where)&(now>where)&(present.any(1)|admit)
 sequence=np.where(rank>where[:,None],np.where(rank<=now[:,None],rank-1,rank),rank)
 change=np.where(rank==where[:,None],wanted[:,None],take(ordered,sequence))
 shifted=take(change,(unused.cumsum(1)-1).clip(0))
 out=np.where(unused&ok[:,None],shifted,anchor)
 need(np.array_equal(known[out],known[anchor]),'Supported role changed')
 return out
def exchange(anchor,known,offer,test,protect=1):
 # Replace only a late transfer target that has weaker independent support.
 nd=~known[anchor]
 selected=nd&(nd.cumsum(1)>protect)
 at=selected&(selected[:,::-1].cumsum(1)[:,::-1]==1)
 free=~(anchor==offer[:,None]).any(1)
 return np.where((test&free)[:,None]&at,offer[:,None],anchor)
def place(known,anchors,votes,quality,valid):
 n=len(valid)
 need(valid.shape==(n,)and valid.dtype==bool and known.shape==(N,)and known.dtype==bool,'Wrong membership')
 for k in SCORES:
  need(votes[k].shape==(n,12)and quality[k].shape==(n,8)and np.isfinite(quality[k]).all(),'Unexpected shape '+k)
  need(votes[k].min()>=0 and votes[k].max()<N and not known[votes[k]].any(),'Unexpected role '+k)
  need((np.diff(np.sort(votes[k],axis=1),axis=1)>0).all(),'Repeated nominee')
 eligible=valid
 rate,sharp,pop,counter,background=(votes[k][:,0]for k in ('rate','gain','popular','exclusive','individual'))
 q=quality['rate']
 witnessed=(q[:,6]>=4)&(q[:,2]>.18)&(q[:,3]>.24)&(q[:,7]>=2.)
 aligned=np.stack([votes[k][:,0]==rate for k in ('gain','spread','context','exclusive','specific')],1).sum(1)
 confirmed=eligible&witnessed&(aligned>=2)
 stable=confirmed&(aligned>=3)
 first=eligible&(quality['popular'][:,6]>=4)&(quality['popular'][:,2]>.28)
 sure=anchors['correct'];wide=anchors['broad'];visible=anchors['exact_visible']
 root=anchors['exact_rank']
 cover=anchors['exact_preserve']
 source=np.stack([v[:,0]for v in votes.values()],1)
 common=(source==rate[:,None]).sum(1)
 sampled=first&np.any(votes['rate'][:,:3]==pop[:,None],axis=1)
 verified=stable&((wide==rate[:,None]).any(1)|(sure==rate[:,None]).any(1))
 agreement=eligible&(q[:,7]>=2.)&(q[:,2]>.08)&(q[:,6]>=4)&(aligned>=1)
 distinct=confirmed&(q[:,4]<.05)
 near=confirmed&((q[:,1]>.20)|(common>=5))
 def move(x,condition=confirmed,nomination=rate,admit=True,position=0):
  return rerank(x,known,nomination,condition,position,admit)
 def recent(x,test,key=rate,depth=2):
  return exchange(x,known,key,test,protect=depth)
 offered=move(visible,stable)
 unchanged=(wide==rate[:,None]).any(1)
 same=(sure==rate[:,None]).any(1)
 latter=move(visible,confirmed,admit=False)
 ranked=move(root,confirmed,admit=False)
 # Since the first-stage surface is a deep search, admission can be
 # restricted to a late position, keeping the incumbent leader intact.
 body=recent(latter,confirmed)
 paid=recent(ranked,confirmed)
 high=confirmed&(common>=4)
 elevated=recent(latter,high)
 veto=eligible&(quality['gain'][:,6]>=3)&(aligned>=3)
 paid2=recent(root,stable)
 retained=recent(root,eligible,anchors['first'][:,0])
 # Separate score agreement from a first-vote mechanism.
 winner=(anchors['first'][:,0]==rate)
 endorsed=(quality['rate'][:,2]>.4)&(quality['rate'][:,3]>.4)
 eligible_front=eligible&winner&endorsed&((root==rate[:,None]).any(1))
 tiers=dict(inside=move(root,confirmed,admit=False),leader=move(root,stable),coverage=offered,
     eligible=move(visible,agreement),consensus=move(visible,verified),gain=move(visible,confirmed,sharp),
     nominee=move(visible,sampled,pop),duo=move(visible,confirmed&(sharp==rate)),solo=move(visible,eligible,background),
     standard=move(visible,first,pop),charge=move(sure,stable),spare=recent(visible,confirmed),
     transfer=move(cover,stable),reorder=move(cover,confirmed,admit=False),
     uncertain=move(cover,agreement,position=1),early=move(wide,stable),solid=move(visible,near),
     novel=move(visible,distinct),adaptive=move(visible,confirmed,position=np.where(unchanged|same,0,1)),
     rare=move(root,distinct),combined=recent(offered,sampled,pop),
     group=move(visible,eligible&(aligned>=2)&(q[:,7]>0.)),
     back=latter,recruit=body,verified=elevated,reward=paid,order=paid2,
     anchored=recent(visible,veto),conserve=recent(visible,eligible&(common>=3)),
     broad_spare=recent(cover,confirmed),retain=retained,
     agreement=recent(ranked,eligible,anchors['first'][:,0]),
     targeted=move(root,eligible_front,admit=False),offer=recent(body,eligible&~confirmed,anchors['first'][:,0]))
 need(tuple(tiers)==CASCADE,'Unrecognized policy')
 for k,order in tiers.items():
  old=anchors[parent(k)]
  mask=known[old]
  need(np.array_equal(order[mask],old[mask])and np.array_equal(known[order],mask),'Moved supported position')
  need((np.diff(np.sort(order,axis=1),axis=1)>0).all(),'Duplicate')
  need(np.array_equal(order[~valid],old[~valid]),'No trusted neighbour')
 return tiers
def parent(name):
 if name in ('inside','leader','rare','reward','order','retain','targeted','agreement'):return 'exact_rank'
 if name in ('transfer','reorder','uncertain','broad_spare'):return 'exact_preserve'
 if name=='charge':return 'correct'
 if name=='early':return 'broad'
 return 'exact_visible'
