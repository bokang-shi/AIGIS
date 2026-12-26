"""Diagnostic on full eligible outcomes after GP transport predictions seal."""
from rank_functions18 import *
import residual_fit18 as gp, residual_verify18 as audit, winner_axis18 as axis
import argparse,gc
TESTS=([(m+'_residual',m+'_'+c)for m in gp.MODELS0 for c in ('assigned','raw')]+
       [(key+'_residual','prior')for key in gp.MODELS0]+
       [('conditioned_'+role,'gaussian_'+role)for role in ('raw','residual')]+
       [('gaussian_'+role,'vote_'+role)for role in ('raw','residual')])
def collect(a,x,d,e,cert):
 current=x['observed__enter']
 native=axis.references()[1]
 index=np.full(TGT,-1,'i4');axis0=np.flatnonzero(a['ok'])
 index[axis0]=np.arange(len(axis0))
 measured=np.zeros((N,TGT),bool);measured[d['allowed']]=a['signed'][d['allowed']]!=0
 q,t=np.where(measured);assert (index[t]>=0).all()
 scores=np.empty((len(q),len(gp.OUTPUTS),2),'f')
 challenged=np.zeros((N,10,len(gp.OUTPUTS),2),'f')
 top=np.full((N,len(gp.OUTPUTS),2,10),-1,'i2')
 more=np.full((N,gp.WIDTH),-1,'i2')
 used=np.zeros(N,'i1');proof=[]
 for k in range(4):
  packet,att,pin=audit.replay(k,d,e,cert)
  src=gp.area(k)/'scores.npy';diag=att['panels'][str(k)]
  assert diag['responses']==sha(src)
  raw=np.load(src,mmap_mode='r')
  tr,i=gp.partition(d,k,k)
  np.testing.assert_array_equal(packet['ids'][i,:72],native[i])
  assert raw.shape==(len(i),len(axis0),len(gp.OUTPUTS),2)
  proof.append(pin)
  used[i]+=1;rank=packet['direct'][i]
  top[i]=rank;more[i]=packet['ids'][i,72:]
  physical=np.full(N,-1,'i4');physical[i]=np.arange(len(i))
  take0=physical[q]>=0;rows=physical[q[take0]];addr=index[t[take0]]
  scores[take0]=raw[rows,addr]
  c=index[current[i]];assert c.min()>=0
  challenged[i]=raw[np.arange(len(i))[:,None],c]
  # Recompute every ranked target from scratch on the full 2,117 slots.
  for ii in range(0,len(i),256):
   sl=slice(ii,ii+256);v=raw[sl]
   assert np.isfinite(v).all()
   for j in range(len(gp.OUTPUTS)):
    for h in range(2):
     order=np.argsort(-v[:,:,j,h],axis=1,kind='stable')[:,:10]
     np.testing.assert_array_equal(axis0[order],rank[sl,j,h])
  del packet,raw;gc.collect()
 np.testing.assert_array_equal(used,d['allowed'])
 return top,more,q,t,scores,challenged,proof
def evaluate(a,available,earlier,native,top,more,q,t,scores,challenged):
 current=earlier['observed__enter']
 admitted=np.column_stack([native,more]);validate(admitted,a['ok'],pad=True)
 scopes={'eligible':available,'distant':available&(a['sim']<.50),'new':available&(a['sim']<.35),
     'kinase':available&(a['signed'][:,a['family']=='Kinase']>0).any(1),
     'sparse':available&(a['signed'][:,a['sparse']]>0).any(1),
     'multi':available&(a['n']>1),
     'first_missed':available&(labels(a,current)[:,0]<=0)&(a['n']>0),
     **{f'fold{k}':available&(a['fold']==k) for k in range(4)}}
 ref=metrics(a,current);results={};relative=[];summary=[]
 for j,name in enumerate(gp.OUTPUTS):
  for i,rule in enumerate(('active','utility')):
   tag=name+'__'+rule
   order=np.where(available[:,None],top[:,j,i],current)
   validate(order,a['ok'])
   out=metrics(a,order);results[tag]=out
   summary.append(difference(a,out,ref,tag,'observed',available,'eligible'))
 for left,right in TESTS:
  for rule in ('active','utility'):
   x=left+'__'+rule;y=right+'__'+rule
   for scope,keep in scopes.items():
    if rule=='active'and scope!='eligible':continue
    relative.append(difference(a,results[x],results[y],x,y,keep,scope))
 outcome=a['signed'][q,t]>0
 assert (a['signed'][q,t]!=0).all()
 inside=(native[q]==t[:,None]).any(1);outside=(more[q]==t[:,None]).any(1)
 assert not (inside&outside).any()
 signed= scores[:,:,0]-(scores[:,:,0]-scores[:,:,1])/.36
 # These are scores. Calibration metrics for actual logits or probabilities
 # would have no probabilistic interpretation here, so retain AUROCs only.
 cases={'all':np.ones(len(q),bool),'inside':inside,'added':outside,'unproposed':~inside,'kinase':a['family'][t]=='Kinase',
     'sparse':a['sparse'][t],'unfamiliar':a['sim'][q]<.5}
 auc=[]
 for scope,keep in cases.items():
  v={tag:signed[keep,i]for i,tag in enumerate(gp.OUTPUTS)}
  rows=compare_predictions(v,TESTS,outcome[keep],q[keep],t[keep],a['groups'],scope)
  auc.extend({k:x for k,x in row.items()if not k.startswith(('logloss','brier'))}for row in rows)
 panel=[];challenge=[]
 candidate=labels(a,native);signal=labels(a,more)
 baseline=(candidate>0).sum(1)
 for scope,keep in scopes.items():
  for i,channel in enumerate(('prior','conditioned_residual','gaussian_raw','vote_raw')):
   added=signal[:,24*i:24*(i+1)]
   sa=(signal[:,:(i+1)*24]>0).sum(1);wa=signal[:,:24*(i+1)]<0
   panel.append(dict(scope=scope,added_by=channel,queries=keep.sum(),positive=(keep&(a['n']>0)).sum(),
      slots=(more[keep,24*i:24*(i+1)]>=0).sum(),active=(added[keep]>0).sum(),weak=(added[keep]<0).sum(),
      cumulative_active=sa[keep].sum(),cumulative_weak=wa[keep].sum(),recovered=(keep&(baseline==0)&(sa>0)).sum(),
      without_any=(keep&(a['n']>0)&(baseline==0)).sum()))
  lead=labels(a,current)
  i,j=np.where(((lead[:,0:1]>0)!=(lead[:,1:]>0))&keep[:,None])
  if len(i)==0:continue
  direction=np.where(lead[i,j+1]>0,1.,-1.)
  v=challenged[:,:,:,1]
  correct=.5+.5*np.sign((v[i,j+1]-v[i,0])*direction[:,None])
  for u,w in TESTS:
   la,lb=(gp.OUTPUTS.index(name)for name in (u,w))
   a0,b0=correct[:,la],correct[:,lb];delta,lo,hi=ci(a0-b0,a['groups'][i])
   challenge.append(dict(scope=scope,model=u,reference=w,pairs=len(i),queries=len(np.unique(i)),
       originally_wrong=(direction>0).sum(),accuracy=a0.mean(),control=b0.mean(),
       delta=delta,low=lo,high=hi,rescue=(a0[direction>0]>0.5).sum(),damage=(a0[direction<0]<.5).sum()))
 return dict(scores=summary,comparisons=relative,signs=auc,supply=panel,duels=challenge)
def run():
 assert ON_CX3
 start=time.time();d,e,cert=gp.retrieve();a=bank();x,native=axis.references()
 values=collect(a,x,d,e,cert)
 rows=evaluate(a,d['allowed'],x,native,*values[:-1])
 done('residual_raw',[table('residual_raw_'+k,v)for k,v in rows.items()],bank=sha(gp.LATER),source=sha(Path(__file__)),
    history=sha(gp.TRACE),proof=values[-1],code={f:sha(HERE/(f+'.py'))for f in ('residual_bank18','residual_fit18',
    'residual_verify18','winner_axis18','rank_functions18','bench')},earlier=axis.OLD,eligible=d['allowed'].sum(),
    seconds=time.time()-start,note='Full held 2117-eligible development axis. Every rank recomputed from sealed score tensors. Novel slots counted only once in fixed order. AUROC on measured interactions only.')
 log('leading posterior',max(rows['scores'],key=lambda r:r['map10']))
def fixture():
 a=bank();x,native=axis.references();yes=np.arange(N)%113!=0
 valid=np.where((a['signed']!=0)&yes[:,None]);q,t=valid
 rng=np.random.default_rng(723);m=len(gp.OUTPUTS)
 orders=np.broadcast_to(a['orig'][:,None,None,:],(N,m,2,10))
 extra=np.full((N,96),-1,'i2');extra[:,:64]=np.flatnonzero(a['ok'])[:64]
 for i in range(0,N,512):
  v=extra[i:i+512];v[(v[:,:,None]==native[i:i+512,None,:]).any(2)]=-1
 signals=rng.normal(size=(len(q),m,2)).astype('f')
 held=rng.normal(size=(N,10,m,2)).astype('f')
 data=evaluate(a,yes,x,native,orders,extra,q,t,signals,held)
 print({k:len(v)for k,v in data.items()})
if __name__=='__main__':
 cli=argparse.ArgumentParser();cli.add_argument('--fixture',action='store_true')
 fixture()if cli.parse_args().fixture else run()

