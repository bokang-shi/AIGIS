"""Incremental admission of supported proteins that the molecular-neighbour union missed.

An existing unsupported allocation is an independent input. No comparison
uses a label, a receptor-specific rule, a study, or any other test ligand.
"""
import numpy as np
from metric_policy18 import exchange,direct,top,sort_candidates
MODES=('full','sequence','identity','nominate','assay','shuffle')
def corroboration(rank,ids,valid):
 # One vote per independently fitted ranking per target; combine before
 # dropping the existing pool. Each channel has the same twelve-slot budget.
 z=np.stack(rank,axis=1).astype('i4');n,m,r=z.shape
 assert (z>=0).all()
 t=z.reshape(n,-1)
 order=np.argsort(t,axis=1,kind='stable');ix=np.take_along_axis(t,order,1)
 cut=np.column_stack((np.ones(n,bool),np.diff(ix,axis=1)!=0))
 segment=cut.cumsum(1)-1
 count=np.zeros_like(segment);score=np.zeros_like(segment,dtype='f')
 nominee=np.full_like(segment,-1)
 p=np.arange(n)[:,None]
 np.add.at(count,(p,segment),1)
 np.add.at(score,(p,segment),((order%r)+1.75)**(-.75))
 nominee[p,segment]=ix
 assert count.max()<=m
 old=((nominee[:,:,None]==ids[:,None])&valid[:,None]).any(2)
 metric=np.where(~old&(nominee>=0),score+.03*count,-1.)
 order=np.argsort(-metric,axis=1,kind='stable')[:,:6]
 take=lambda v:np.take_along_axis(v,order,axis=1)
 ok=take(metric)>0
 return np.where(ok,take(nominee),-1).astype('i4'),take(count)*ok,take(score)*ok
def backbone(ids,valid,pred,prior,signal,ranks):
 h=pred.astype('f')
 a=h[:,:,3];sign=h[:,:,2];g=signal['full']
 positive=lambda x:x[:,:,0]+.18*(x[:,:,1]+x[:,:,2])
 avg=sum(signal[k][:,:,3]for k in MODES[:4])*.25
 joint=(.27*positive(g)+.32*positive(signal['assay'])+.26*positive(signal['identity'])+.15*positive(signal['nominate']))
 selective=.62*sign+.38*joint
 def candidates(priority):
  ids0=sort_candidates(ids,valid,priority)
  return top(np.column_stack([ids0,prior]))
 human=.12*np.logaddexp(0.,-joint)
 spare=.35*np.logaddexp(0.,-selective)+.14*np.logaddexp(0.,h[:,:,4])
 basic=candidates(a);main=candidates(a+.23*avg-human)
 balanced=candidates(a+.18*avg-spare)
 strict=candidates(.8*a+.10*avg-1.07*np.logaddexp(0.,-selective)-.42*np.logaddexp(0.,h[:,:,4]))
 yield 'native',basic
 yield 'formula',candidates(a+.18*g[:,:,3]-.16*np.logaddexp(0.,-positive(g)))
 yield 'exposure',candidates(a+.23*avg)
 yield 'shuffled',candidates(a+.23*signal['shuffle'][:,:,3])
 yield 'main',main
 yield 'balanced',balanced
 yield 'strict',strict
 lead,vote,score=corroboration([ranks[k]for k in MODES[:4]],ids,valid)
 shadow,placebo,background=corroboration([ranks['shuffle']],ids,valid)
 for source,ref,slots,gate in [
   ('single',main,[5,8],lead),('back',main,[7,9],lead),('spread',main,[3,5,7,9],lead),
   ('consensus',main,[4,7,9],np.where(vote>=2,lead,-1)),
   ('anchored',balanced,[4,7,9],np.where(vote>=3,lead,-1)),
   ('placebo',main,[4,7,9],shadow),('aggressive',main,[2,4,6,8],np.where(vote>=2,lead,-1)),
   ('early',main,[1,3,6,8],np.where((vote>=3)&(score>1.05),lead,-1))]:
  parts=[];s=0
  for j,k in enumerate(slots):
   parts.extend((ref[:,s:k-j],gate[:,j:j+1]));s=k-j
  parts.append(ref[:,s:])
  yield source,top(np.column_stack(parts))
def routes(orders,known,ids,valid,pred,query,prior,signal,ranks):
 cov=.55*query[:,0]+.25*np.where(valid,pred[:,:,3],-1.e5).max(1)+.20*(query[:,1]-1.)
 for label,body in backbone(ids,valid,pred,prior,signal,ranks):
  assert known[body].all()
  yield label+'_restricted',body
  for variant in ('all_base','sign_base','all_projection_toward','sign_projection_toward'):
   a=exchange(orders[variant],known,body)
   key=variant.replace('_projection_toward','_prior')
   yield label+'_'+key,a
   if variant!='all_projection_toward'and label not in ('main','spread'):continue
   yield label+'_'+key+'_sure',np.where((cov>.90)[:,None],body,a)
   shield=top(np.column_stack((body[:,:1],a)))
   yield label+'_'+key+'_shield',np.where((cov>1.05)[:,None],body,shield)
