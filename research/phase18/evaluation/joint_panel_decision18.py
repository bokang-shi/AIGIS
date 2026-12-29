"""Post-fit Joint Prediction alternatives with independent first-study nominations.

The model inputs are the same published-development nominees for each query,
plus a supplied chemical library. The two new lookups are query-only first-study
forecasts. No outcome or study information is used to make a prediction.
"""
import numpy as np
from joint_panel_lane18 import take,winner,need,promote,vacancies
POLICIES=('correct','resolve','locked','reserve','change','mix','broad','focused','motion','pulse',
     'nominations','double','council','proof','confirm','member','uptake','solo_vote','single_vote',
     'low_confidence','tail_control','expanded','rebalance','early_credit')
def decision(sure,early,known,direct,single,solo,peers,similarity):
 n=len(sure)
 if not n:raise ValueError('No molecules')
 for x,width in [(sure,10),(early,10),(single,12),(solo,12),(direct['joint'],12)]:
  need(x.shape==(n,width)and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<len(known),'Review index')
  need((np.diff(np.sort(x.astype('i4'),axis=1),axis=1)>0).all(),'Duplicate reviewed target')
 need(known[direct['joint']].all()and not known[single].any()and not known[solo].any(),'Training status mismatch')
 need(peers.shape==similarity.shape==(n,12)and np.isfinite(similarity).all(),'Invalid voter fields')
 ok=(peers>=0)&(similarity>.33)
 evidence=ok.any(1)
 c=direct['joint_gate'];need(c.shape==(n,5)and np.isfinite(c).all(),'Direct confidence')
 credit=c[:,3];margin=c[:,1];sign=c[:,4]
 direct_early=known[early];a=~direct_early[:,0]
 d,available=winner(early,known,True)
 t,opportunity=winner(early,known,False)
 same_t=t==winner(sure,known,False)[0]
 top=direct['joint'][:,0];agree=available&(top==d)
 high=(credit>0.)&(margin>1.2)&(sign>.6)
 sure_hit=(credit>1.)&(margin>2.)&(sign>1.)
 fragile=(~agree)&((margin<1.)|(credit<-.55))
 unsupported=opportunity&~a
 nomination=np.column_stack([single[:,0],solo[:,0],single[:,1],solo[:,1]])
 joined=np.concatenate([nomination,single],axis=1)
 first=~np.tril(joined[:,:,None]==joined[:,None,:],-1).any(2)
 nominees=take(joined,np.argsort(~first,axis=1,kind='stable'))[:,:12]
 ranked_direct=np.sum(np.stack([direct[k][:,0]==top for k in ('joint','credit','list','measured','specific','rarity')],1),axis=1)
 support=(ranked_direct>=5)
 # Prefer an early unknown contender where the historical direct order has
 # little support. The conservative alternative starts from the sure list.
 base=np.where((direct_early.sum(1)>=8)[:,None],sure,early)
 wanted=2*(~high&evidence).astype('i4')
 def offer(x,ids=nominees,protect=False,counts=wanted):
  fixed=((x[:,:,None]==direct['joint'][:,None,:2]).any(2))&protect
  return vacancies(x,known,ids,counts,fixed,direct=True,floor=7)
 def known_head(x,condition):
  return promote(x,top,condition&known[x[:,0]])
 def claim(x,condition):
  return promote(x,t,condition&unsupported)
 def surprise(w):return promote(w,top,sure_hit&support)
 preserved=known_head(sure,high&support)
 careful=known_head(sure,sure_hit&support)
 stable=known_head(base,sure_hit&support)
 choose=claim(stable,fragile)
 strict=claim(base,fragile&same_t)
 new=offer(stable)
 ballots=offer(early,counts=np.where(evidence&~sure_hit,2,0))
 cautious=offer(careful,protect=True,counts=np.where(evidence&(credit<-1.6)&~support,1,0))
 add=offer(sure,protect=True)
 tail=offer(stable,nominees[:,::-1])
 select=np.where((a&~support)[:,None],early,sure)
 # If a joint signal is absent, keep the corresponding Independent anchor.
 rows=dict(correct=preserved,resolve=careful,locked=add,reserve=cautious,
      change=stable,mix=new,broad=offer(choose),focused=offer(strict),motion=choose,
      pulse=offer(claim(stable,~agree&(margin<.5))),nominations=offer(early),double=ballots,
      council=offer(select),proof=offer(stable,protect=True),confirm=surprise(sure),
      member=offer(claim(stable,same_t&~agree&(margin<1.5))),
      uptake=offer(known_head(base,high&support)),solo_vote=offer(stable,solo),
      single_vote=offer(stable,single),low_confidence=offer(claim(stable,same_t&((credit<-1.3)|(margin<.35)|(sign<.15)))),
      tail_control=tail,expanded=offer(stable,counts=np.where(evidence&~high,3,0)),
      rebalance=offer(np.where((a&support&~high)[:,None],sure,stable)),
      early_credit=known_head(early,sure_hit&support))
 need(tuple(rows)==POLICIES,'Policy registry')
 safety={'correct','resolve','locked','reserve','council','confirm'}
 for k,x in rows.items():
  x[~evidence]=(sure if k in safety else early)[~evidence]
  need(x.min()>=0 and x.max()<len(known)and (np.diff(np.sort(x,axis=1),axis=1)>0).all(),'Ranking '+k)
 return rows
def forecast(sure,early,known,direct,single,solo,peers,similarity,batch=768):
 if not 1<=batch<=4096 or len(sure)==0:raise ValueError('Invalid batch size')
 n=len(sure);out={k:np.empty((n,10),'i4')for k in POLICIES}
 for start in range(0,n,batch):
  q=slice(start,start+batch)
  rows=decision(sure[q],early[q],known,{k:v[q]for k,v in direct.items()},
                single[q],solo[q],peers[q],similarity[q])
  for k,x in rows.items():out[k][q]=x
 return out
