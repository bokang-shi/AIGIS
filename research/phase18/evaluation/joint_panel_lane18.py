"""Preserve high-value members and offer a small number of first-study nominations.

All scores and ranks must originate from the same historical mask and supplied
library, or from a strictly earlier reference. No outcomes or study identifiers
enter the policy. It never consults model scores for a different query.
"""
import numpy as np
from joint_panel_policy18 import profile,need,take,direct_fusion
from joint_panel_response18 import direct_only

def vacancies(order,known,candidates,offers,keep,*,direct=False,floor=7):
 # Reserve high ranks, the best of each role and mutually-confirmed members.
 # Constant-cost changes at the tail are processed in parallel per proposal.
 allowed=(np.arange(10)[None,:]>=floor)&~keep
 for role in (known[order],~known[order]):allowed&=(~role)|(role.cumsum(1)>1)
 if direct:allowed&=known[order]
 absent=~(candidates[:,:,None]==order[:,None,:]).any(2)
 free=take(candidates,np.argsort(~absent,axis=1,kind='stable'))
 accepted=np.minimum(np.minimum(allowed.sum(1),absent.sum(1)),offers)
 replace=allowed&(allowed[:,::-1].cumsum(1)[:,::-1]<=accepted[:,None])
 result=np.where(replace,take(free,(replace.cumsum(1)-1).clip(0)),order)
 need(np.array_equal(result[:,:floor],order[:,:floor]),'High slots moved')
 if direct:need(np.array_equal(result[~known[order]],order[~known[order]]),'Unsupported slot moved')
 return result

def promote(base,request,mask,where=0):
 any_hit=(base==request[:,None])
 idx=any_hit.argmax(1)
 accept=mask&any_hit.any(1)&(idx>where)
 rank=np.arange(10)[None,:]
 insert=(rank==where)&accept[:,None]
 shift=accept[:,None]&(rank>where)&(rank<=idx[:,None])
 return np.where(insert,request[:,None],np.where(shift,np.roll(base,1,axis=1),base))
def winner(base,known,active):
 role=known[base]==active
 first=take(base,role.argmax(1)[:,None])[:,0]
 return first,role.any(1)
def compete(sure,early,known,direct,novel,peers,similarity):
 n=len(sure)
 ok=(peers>=0)&(similarity>.33)
 coverage=ok.sum(1)
 strong=(ok&(similarity>=.48)).sum(1)>1
 peak=np.where(ok,similarity,0.).max(1)
 power=(np.maximum(np.where(ok,similarity,0.)-.33,0.)/.32)**2
 effective=power.sum(1)**2/np.maximum((power**2).sum(1),1.e-8)
 linked=(effective>1.3)&(power.sum(1)>.30)
 c=direct['joint_gate'];score=c[:,3];margin=c[:,1];sign=c[:,4]
 lead=~known[early[:,0]]
 unknown=~known[early]
 adviser,_,heads=profile([direct[k] for k in ('joint','credit','measured','list','specific','rarity')],
                         [1.,.60,.60,.45,.40,.50])
 adviser=adviser[:,:12]
 topd=adviser[:,0]
 coherent=(heads[:,0]>=4)&(sign>.6)
 credible=coherent&(score>-.80)&(margin>.70)
 supported=coherent&(score>.38)&(margin>1.15)
 doubt=(score<-1.3)|(margin<.35)|(sign<.15)
 faint=(score<-.55)|(margin<1.)
 supported_lead=known[sure[:,0]]
 top_t,active=winner(early,known,False)
 vote=(top_t==winner(sure,known,False)[0])&active
 dfirst,prior=winner(early,known,True)
 same=prior&(dfirst==topd)
 # Re-evaluate a disagreement within the two earlier rosters.
 use_early=(lead|faint)&(~supported|(sure[:,0]==early[:,0]))
 switch=np.where(use_early[:,None],early,sure)
 d=direct_only(switch,known,adviser,protect=1)
 tail=direct_fusion(switch,known,adviser,.50)
 spare=known[switch]
 overlap=(switch[:,:,None]==adviser[:,None,:4]).any(2)
 # The first proposal is a vote from historically trained, peer-free nominees.
 # The second is a contrast in the current library. Keep both paths separable.
 choices,weight,count=profile([novel[k]for k in ('original','overlap','distinct','solo')],
      [1.,.4,.6,1.])
 choices=choices[:,:12]
 baselines=np.column_stack([novel['original'][:,0],novel['solo'][:,0],novel['original'][:,1],novel['solo'][:,1]])
 # Eliminate duplicates while retaining the support of agreeing nominators.
 routes=np.concatenate([baselines,choices],axis=1)
 unique=~np.tril(routes[:,:,None]==routes[:,None,:],-1).any(2)
 routes=take(routes,np.argsort(~unique,axis=1,kind='stable'))[:,:12]
 eligible=(coverage>0)&~supported
 gate=eligible&(lead|doubt|~credible)
 budget=gate.astype('i4')+(gate&linked&doubt).astype('i4')
 free=np.zeros_like(sure,bool)
 def add(order,proposal,qty,floor=7,preserve=False):
  keep=(order[:,:,None]==adviser[:,None,:3]).any(2)if preserve else free
  return vacancies(order,known,proposal,qty,keep,direct=True,floor=floor)
 def score_ap(order,move):
  return promote(order,top_t,active&~lead&move)
 out=dict(switch=switch,protect=d,back=tail)
 out['offer']=add(early,routes,budget)
 out['fixed']=add(switch,routes,budget,7,True)
 out['votes']=add(switch,choices,budget,7,True)
 out['locked']=add(sure,routes,budget,7,True)
 out['combine']=add(d,routes,budget,7,True)
 out['flexible']=add(tail,routes,budget,7,True)
 out['rare']=add(early,routes,eligible.astype('i4')*2)
 out['all']=add(early,routes,eligible.astype('i4')*3,6)
 out['breadth']=add(switch,routes,np.where(gate,3,0),6,True)
 focus=vote&~same&doubt&strong
 shifted=score_ap(switch,focus)
 out['turn']=add(shifted,routes,budget,7,True)
 first=score_ap(switch,~same&faint)
 out['max']=add(first,routes,budget,7,True)
 out['cover']=add(switch,routes,np.where(faint,2,1),7)
 out['lead']=add(promote(switch,topd,coherent&(score>0.)&(margin>2.5)&~same),routes,budget,7,True)
 for k,v in out.items():
  v[coverage==0]=early[coverage==0]
  need((np.diff(np.sort(v,axis=1),axis=1)>0).all(),'Duplicate forecast '+k)
 return out
