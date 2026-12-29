"""Paired 2×2 test of registration and conditional-active predictions.
The two component effects and the non-additive interaction use the exact
same query-target opportunities and the same group-clustered gradients.
"""
from intercept_sign18 import *
from rank_functions18 import area_influence,ci_delta
def compute():
 q,ids,slots,scores,proof=accepted()
 assert sha(BANK/'bank_later.npz')==BENCH_HASH['bank_later.npz']
 a=bank();ii=np.broadcast_to(q[:,None],ids.shape);truth=a['signed'][ii,ids]>0
 m=scores['observed'];s=scores['conditional']
 r=scores['recognized'];b=scores['nou']
 # Product probabilities are ranked by monotone log odds.
 scores=[rule.product(m,s),rule.product(r,s),rule.product(m,b),rule.product(r,b)]
 weights={'registration':[-1,1,0,0],'conditional':[-1,0,1,0],
          'both':[-1,0,0,1],'interaction':[1,-1,-1,1]}
 groups=a['groups'][ii];rows=[]
 for condition,valid in [('all',np.ones(len(q),bool)),('distant',a['sim'][q]<.5),('near',a['sim'][q]>=.5)]:
  primary=np.broadcast_to(valid[:,None],truth.shape)
  remove={'none':primary}
  for label,axis in [('group',groups),('protein',ids)]:
   targets,counts=np.unique(axis[primary],return_counts=True)
   most=targets[np.argsort(-counts,kind='stable')]
   for number in (1,5,10):
    remove[label+'_'+str(number)]=primary&~np.isin(axis,most[:number])
  for key,mask in remove.items():
   y=truth[mask]
   cluster,ix=np.unique(groups[mask],return_inverse=True);size=len(cluster)
   auc=[];der=[]
   for array in scores:
    value,influence=area_influence(array[mask],y,ix.ravel(),size)
    auc.append(value);der.append(influence)
   for name,w in weights.items():
    d,lo,hi=ci_delta(np.dot(w,auc),np.asarray(w)@np.stack(der),size)
    rows.append(dict(scope=condition,omit=key,test=name,events=y.size,active=y.sum(),
     groups=size,native=auc[0],registered=auc[1],conditional=auc[2],joint=auc[3],contrast=d,low=lo,high=hi))
   if key=='none':
    log(condition,'joint',round(auc[3],6),'interaction',round(d,6),round(lo,6),round(hi,6))
 path=table('intercept_factorial',rows)
 done('intercept_factorial',[path],source=sha(Path(__file__)),assets=proof,benchmark=BENCH_HASH,
    control=OLD,scope='Retrospective decomposition of AUROC on recorded-active discrimination. Omitted units selected by opportunity count.')
if __name__=='__main__':compute()
