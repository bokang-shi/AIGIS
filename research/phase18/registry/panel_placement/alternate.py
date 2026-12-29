"""Optional additional independent-query decisions. Only supply screened orders."""
import numpy as np
from fixed import series_reception18 as rank,series_guard18 as guard
try:
 from .portfolio import require,checked,place
except ImportError:
 from portfolio import require,checked,place

RULES=('head','whole','whole_head','response','strict','temporal','temporal_head','temporal_response','consensus','consensus_head')
def ranked_fill(primary,old,available):
 first=np.where(available[primary],primary,-1)
 fallback=np.where(available[old],old,-1)
 items=rank.candidates(fallback,first)
 offset=np.argsort(items<0,axis=1,kind='stable')[:,:10]
 return np.take_along_axis(items,offset,axis=1)
def deliver(original,choice,available,safe,head=False):
 keep=available[original]
 if head:
  leading=np.where(keep&(keep.cumsum(1)==1),original,-1)
  items=rank.candidates(choice,leading)
  loc=np.argsort(items<0,axis=1,kind='stable')[:,:10]
  choice=np.take_along_axis(items,loc,axis=1)
 ix=(keep.cumsum(1)-1).clip(min=0)
 out=np.where(keep&safe[:,None],np.take_along_axis(choice,ix,axis=1),original)
 checked(out,len(original))
 require(np.array_equal(original[~keep],out[~keep])and np.array_equal(available[out],keep),'fixed ranks')
 if head:
  first=keep&(keep.cumsum(1)==1)
  require(np.array_equal(original[first],out[first]),'changed protected head')
 return out.astype(original.dtype)
def decisions(panel,original,refine,forecast,strict=None,rules=('head',)):
 """Return only requested orders. The strict input must contain ten supported identities."""
 requested=set(rules)
 require(requested and requested<=set(RULES),'alternative')
 full=checked(original,len(original));direct=checked(refine,len(full))
 combined=place(panel,full,direct,forecast)
 known=panel.known;allow=panel.compatible;safe=forecast['safe']
 common=dict();whole=known[full].all(1)
 if 'whole'in requested:common['whole']=np.where(whole[:,None],combined,full)
 if requested&{'head','whole_head'}:
  head=deliver(full,ranked_fill(combined,direct,allow),allow,safe,True)
  if 'head'in requested:common['head']=head
  if 'whole_head'in requested:common['whole_head']=np.where(whole[:,None],head,full)
 if 'response'in requested:
  common['response']=guard.apply(full,direct,forecast,panel.axes,known,allow,'third','observed')
 if not requested<=set(common):
  require(strict is not None,'missing supported-only input')
  frozen=checked(strict,len(full));require(known[frozen].all(),'strict input')
  if 'strict'in requested:common['strict']=deliver(full,ranked_fill(frozen,direct,allow),allow,safe)
  if 'temporal_response'in requested:
   filtered=guard.apply(frozen,frozen,forecast,panel.axes,known,allow,'third','observed')
   common['temporal_response']=deliver(full,ranked_fill(filtered,direct,allow),allow,safe)
  if not requested<=set(common):
   protected=place(panel,frozen,frozen,forecast)
   nominees=ranked_fill(protected,direct,allow)
   if requested&{'consensus','consensus_head'}:
    u=np.where(allow[protected],protected,-1)
    v=np.where(allow[direct],direct,-1)
    mix=rank.blend(u,v,alpha=.5)
   for k in requested-set(common):
    values=mix if k.startswith('consensus')else nominees
    common[k]=deliver(full,values,allow,safe,k.endswith('_head'))
 require(set(common)==requested,'missing policy')
 return common
def predict_variant(panel,smiles,packed,graph,text,refine,orders,*,rule='head',strict=None):
 """Score a single query or aligned batch. All orders must use the same parent order."""
 lines=[smiles]if isinstance(smiles,str)else list(smiles)
 require(1<=len(lines)<=256 and len(lines)==len(refine)and len(orders)>0,'row count')
 packet=panel.predict(packed,graph,text,smiles=lines)
 return {name:decisions(panel,v,refine,packet,strict,(rule,))[rule]for name,v in orders.items()}

