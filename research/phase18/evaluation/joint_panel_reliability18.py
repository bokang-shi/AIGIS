"""Independent query-local actions on the fused signals of a supplied library."""
import numpy as np
from joint_panel_lane18 import profile,vacancies,promote,winner,need,take,direct_fusion

def shift(order,value,pos,accept):
 where=np.arange(10)[None,:]
 present=(order==value[:,None]);has=present.any(1)
 old=present.argmax(1)
 choose=has&accept
 i=np.where(choose,pos,old)
 assert np.all((i>=0)&(i<=9))
 rearrange=np.where((where>=old[:,None])&(where<i[:,None]),where+1,
    np.where((where>i[:,None])&(where<=old[:,None]),where-1,where))
 rearrange=np.where(where==i[:,None],old[:,None],rearrange)
 return take(order,rearrange)
def tune(sure,early,known,d,u,peers,weights):
 n=len(early)
 eligible=(peers>=0)&(weights>.33)
 over=(eligible.sum(1)>0)
 margin=d['joint_gate'][:,1];strength=d['joint_gate'][:,3];sign=d['joint_gate'][:,4]
 joint=d['joint'][:,0];anchor=early[:,0]
 new=~known[anchor]
 leader,has=winner(early,known,True);novel,due=winner(early,known,False)
 left=known[sure[:,0]]
 introduced=new&left
 nactive=known[early].sum(1)
 agree=(leader==joint)&has
 certain=(margin>.75)&(strength>-.60)&(sign>.3)
 high=(margin>1.2)&(strength>0.)&(sign>.6)
 reliable=(margin>.30)&(strength>-1.3)&(sign>.5)
 direct=known[early]
 can=known[sure]
 conflict=leader!=sure[:,0]
 role=direct[:,0]
 infrequent=(strength<-1.3)|(margin<.35)|(sign<.15)
 evidence=(~known[sure]).any(1)
 source=~known[sure[:,0]]
 robust=(new|~left)&~certain
 alternatives=np.stack([d['joint'],d['measured'],d['specific'],d['calibrated']],1)
 votes=(alternatives[:,:,0]==joint[:,None]).sum(1)
 # The original top-ranked nominee receives corroboration by an alternative
 # nomination list. This is distinct from taking two top slots of one model.
 nominal=np.column_stack([u['original'][:,0],u['solo'][:,0],u['original'][:,1],u['solo'][:,1]])
 sequence=np.concatenate([nominal,u['original']],axis=1)
 once=~np.tril(sequence[:,:,None]==sequence[:,None,:],-1).any(2)
 nominees=take(sequence,np.argsort(~once,axis=1,kind='stable'))[:,:12]
 available=over&~high
 tries=2*available.astype('i4')
 hot=(leader!=joint)&((margin<1.)|(strength<-.55))
 def inject(base,m=2,protect=False):
  frozen=(base[:,:,None]==d['joint'][:,None,:2]).any(2)&protect
  return vacancies(base,known,nominees,np.minimum(tries,m),frozen,direct=True,floor=7)
 def lifted(x,probe):
  return promote(x,novel,role&due&probe)
 def down(x,probe):
  return promote(x,joint,probe&(x[:,0]!=joint))
 def role_merge(origin,late,amount,limit):
  # A direct-only vote, saving confident incumbents at the front.
  cand=direct_fusion(origin,known,d['joint'],amount)
  mask=(candidate:=known[origin])&(candidate.cumsum(1)<=limit)
  order=np.concatenate([np.where(mask,origin,-1),cand,origin],axis=1)
  valid=(order>=0)&known[order.clip(0)]
  first=~np.tril(order[:,:,None]==order[:,None,:],-1).any(2)&valid
  sorted_ids=take(order,np.argsort(~first,axis=1,kind='stable')[:,:10])
  return np.where(candidate,take(sorted_ids,(candidate.cumsum(1)-1).clip(0)),origin)
 roster=np.where((nactive>=8)[:,None],sure,early)
 broad=lifted(roster,hot)
 active=down(roster,new&certain)
 place=down(roster,~agree&certain&(votes>=3))
 same=(novel==winner(sure,known,False)[0])
 first=shift(early,joint,np.where(new,1,0),new&~agree&reliable)
 rescued=promote(early,joint,(~agree)&high)
 frozen=role_merge(roster,d['joint'],.53,1)
 opposed=role_merge(roster,d['joint'],1.3,1)
 o={'strict':roster,'lifted':broad,'active':active,'confident':place,'first':first,'direct':rescued,
   'frozen':frozen,'steep':opposed,'combined':inject(roster),'score':inject(broad),
   'careful':inject(active),'certain':inject(place),'supplement':inject(first),'altered':inject(rescued),
   'head':inject(frozen),'vote':inject(opposed)}
 for k,h in enumerate([high,certain,reliable,strength>-1.1,strength>-2,strength>-2.9]):
  a=down(roster,~agree&h&(votes>=3))
  g=down(roster,new&h)
  q=np.where((new&h)[:,None],sure,roster)
  o['learned_'+str(k)]=inject(a)
  o['fast_'+str(k)]=inject(g)
  o['source_'+str(k)]=inject(q)
 for k,h in enumerate([same&hot,due&(strength<-2.7),same&~agree&(margin<1.5),same&infrequent,
                       same&~agree&(strength<.2),same&~certain&~agree&(margin<.75),~agree&(margin<.5)]):
  a=lifted(roster,h)
  o['transfer_'+str(k)]=inject(a)
 for k,v in o.items():
  v[~over]=roster[~over]
  need((v.min()>=0)and (np.diff(np.sort(v,axis=1),axis=1)>0).all(),k)
 return o
