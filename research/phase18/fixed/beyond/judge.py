"""Locked endpoint readout on the fixed original development roles."""
from train import *
import action
from rank_functions18 import difference,compare_predictions,independence
def collect():
 x,p,native,ok=slate()
 rows=[];receipts={};prior={}
 for k in range(4):
  scores,note=verify_fit(k)
  field=scores['q']
  assert np.array_equal(field,np.flatnonzero(ok&(x['fold']==k)))
  np.testing.assert_array_equal(scores['ids'],x['eligible'][x['slate'+str(k)][field,:WIDTH]])
  assert note['benchmark']==BENCH_HASH['bank_later.npz']
  receipts[str(k)]=sha(proof(k))
  # Legacy predictions are used as evaluation comparators only. They are
  # never a fitted feature or a label in any of the candidate models.
  arch=B/'assay'/f'forecast_{k}.npz';path=ZONE.parent/'assay/reports'/f'forecast_{k}.json'
  meta=json.loads(path.read_text());checked(arch,meta['packet'])
  old=read(arch,'q','ids','scores')
  loc=np.searchsorted(old['q'],field)
  assert np.array_equal(old['q'][loc],field)
  assert np.array_equal(old['ids'][loc,:WIDTH],scores['ids'])
  old_key=meta['options'].index('graph_both')
  scores['historical']=old['scores'][loc,:WIDTH,old_key]
  incumbent=B/'prefix'/f'intercept_{k}.npz'
  record=json.loads(checked(ZONE.parent/'reports'/f'intercept_{k}.json',meta['prior']).read_text())
  checked(incumbent,record['files'][incumbent.name])
  previous=read(incumbent,'q','ids','forecast')
  np.testing.assert_array_equal(old['q'],previous['q']);np.testing.assert_array_equal(old['ids'],previous['ids'])
  scores['intercept']=previous['forecast'][1,loc,:WIDTH]
  rows.append(scores)
  prior[str(k)]=dict(assay=sha(path),intercept=meta['prior'])
 sequence=np.argsort(np.concatenate([f['q']for f in rows]))
 def field(name):return np.concatenate([f[name]for f in rows])[sequence]
 q=field('q');ids=field('ids')
 assert np.array_equal(q,np.flatnonzero(ok))
 v=np.concatenate([f['conditional']for f in rows],axis=1)[:,sequence]
 conditional={name:v[j].astype('d')for j,name in enumerate(VIEWS)}
 conditional['intercept']=field('intercept');conditional['historical']=field('historical')
 from winner_axis18 import OLD
 b=read(checked(B/'scores.npz',OLD['native']),'conditional','ids')
 np.testing.assert_array_equal(native,b['ids'])
 ix=ids[:,:,None]==native[q,None,:];assert np.all(ix.sum(2)==1)
 conditional['archived']=take(b['conditional'][q],np.argmax(ix,2))
 for values in conditional.values():assert values.shape==ids.shape and np.isfinite(values).all()
 return dict(q=q,ids=ids,p=p,support=field('support'),report=field('reported'),conditional=conditional,
             sources=receipts,prior=prior,archived=OLD['native'])
def profiles(d,a,advice):
 q=d['q'];ids=d['ids'];x=d['conditional']
 prior=advice['local']['positions']
 i,j=np.where(a['signed'][q[:,None],ids]!=0)
 y=a['signed'][q[i],ids[i,j]]>0
 st={k:v[i,j].astype('d')for k,v in x.items()}
 # A mean on the logit scale evaluates the ensemble only as an ensemble.
 # Individual control contrasts are retained as well.
 st['null_mean']=np.mean([st['null'+str(k)]for k in range(UPDATES)],axis=0)
 masks=dict(all=np.ones(len(i),bool),inside=prior[i,j]>=0,top=prior[i,j]==0,head=(prior[i,j]>=0)&(prior[i,j]<5),
    tail=prior[i,j]>=5,reserve=prior[i,j]<0,distant=a['sim'][q[i]]<.5,very_distant=a['sim'][q[i]]<.35,
    sparse=a['sparse'][ids[i,j]],**{f'fold{k}':a['fold'][q[i]]==k for k in range(4)})
 contrasts=[('local',v)for v in ['native','support','prior','programme','null0','null1','null2','null_mean','binary','archived','intercept','historical']]
 contrasts+=[('support','native'),('prior','support'),('programme','prior'),('programme','native'),('programme','historical')]
 summary=[];detection=[];prob=[]
 for scope,m in masks.items():
  summary+=compare_predictions({k:v[m]for k,v in st.items()},contrasts,y[m],q[i[m]],ids[i[m],j[m]],a['groups'],scope)
  # Warnings refer to risk among measured outcomes, never universal labels.
  for key,signals in advice.items():
   warn=signals['weak_warning'][i,j]&m
   detection.append(dict(scope=scope,method=key,measured=int(m.sum()),active=int(y[m].sum()),
      warnings=int(warn.sum()),correctly_weak=int((warn&~y).sum()),incorrectly_active=int((warn&y).sum()),
      weak_precision=float((~y[warn]).mean())if warn.any()else None,weak_recall=float((warn&~y).sum()/max(1,(m&~y).sum()))))
  if scope not in ('all','inside','tail'):continue
  bins=np.array([0,.1,.2,1./3.,.5,.7,.9,1.])
  for name in ('native','local','programme','archived'):
   a0=expit(st[name])
   for lower,upper in zip(bins[:-1],bins[1:]):
    members=m&(a0>=lower)&(a0<upper)
    if not members.any():continue
    delta,lo,hi=ci(y[members]-a0[members],a['groups'][q[i[members]]])
    prob.append(dict(scope=scope,method=name,low=lower,high=upper,n=members.sum(),forecast=a0[members].mean(),
       actual=y[members].mean(),difference=delta,lower=lo,upper=hi))
 table('sign',summary);table('flags',detection);table('bins',prob)
 return dict(measured=len(y),positive=int(y.sum()),unique_queries=len(np.unique(q[i])))
def order_scores(d,a,p,steps):
 q=d['q'];old=d['p'];t=d['ids'];reference=pooled_later(p,old)
 initial=metrics(p,reference);assert abs(initial['map10'].sum()/18164.-FROZEN)<1.e-12
 orders={};out=[];replay=[];settings=[];validations={}
 for label,policy in steps.items():
  v=policy['order'];full=reference.copy();full[q]=v
  assert np.array_equal(full[:,:5],reference[:,:5])
  moved=policy['queries'];left=policy['old'];right=policy['new']
  seen=a['signed'][q[moved],t[moved,left]];intervened=a['signed'][q[moved],t[moved,right]]
  assert len(moved)==np.sum(full!=reference)
  assert np.array_equal(t[moved,left],reference[q[moved],policy['slot']])
  assert np.array_equal(t[moved,right],full[q[moved],policy['slot']])
  meta=dict(policy=label,moves=len(moved),replace_weak=(seen<0).sum(),replace_active=(seen>0).sum(),
    admit_weak=(intervened<0).sum(),admit_active=(intervened>0).sum(),
    forecast_fewer_weak=policy['benefit'].sum(),forecast_active_delta=policy['capture'].sum(),
    active_delta=(intervened>0).sum()-(seen>0).sum(),fewer_weak=(seen<0).sum()-(intervened<0).sum(),
    all_uncounted=((seen==0)&(intervened==0)).sum())
  orders[label]=full
  m=metrics(p,full)
  assert np.array_equal(m['hit1'],initial['hit1'])
  assert m['active'].sum()-initial['active'].sum()==meta['active_delta']
  assert initial['weak'].sum()-m['weak'].sum()==meta['fewer_weak']
  settings.append(meta)
  for scope,keep in dict(pooled=np.ones(ALL,bool),later=p['bank']==0,distant=(p['bank']==0)&(p['sim']<.5),
       near=(p['bank']==0)&(p['sim']>=.5),high_multiplicity=(p['n']>1)&(p['bank']==0),
       **{f'fold{k}':(p['bank']==0)&(p['fold']==k)for k in range(4)}).items():
   out.append(difference(p,m,initial,label,'observed__enter',keep,scope))
  validations[label]=digest(full)
 controls=[]
 for scope,mask in [('pooled',np.ones(ALL,bool)),('distant',(p['bank']==0)&(p['sim']<.5))]:
  for key in action.MASK:
   full0='local__'+key
   for alternative,v in orders.items():
    if alternative==full0 or not alternative.endswith('__'+key):continue
    controls.append(difference(p,metrics(p,orders[full0]),metrics(p,v),full0,alternative,mask,scope))
 independence(p,orders,reference)
 table('changes',settings);table('orders',out);table('comparators',controls)
 return validations
def main():
 d=collect();q=d['q']
 steps,signals=action.diagnostics(d['p'][q],d['ids'],d['support'],d['report'],d['conditional'])
 assert sha(BANK/'bank_later.npz')==BENCH_HASH['bank_later.npz']and sha(BANK/'bank_dev.npz')==BENCH_HASH['bank_dev.npz']
 a=bank();p=bank(True)
 np.testing.assert_array_equal(a['signed'],p['signed'][:N])
 meta=profiles(d,a,signals)
 orders=order_scores(d,a,p,steps)
 scorecards('judgement',[LOG/(key+'.tsv')for key in ('changes','orders','comparators','sign','flags','bins')],
  scorer=sha(Path(__file__)),action=sha(ZONE/'action.py'),bench=BENCH_HASH,roles=d['sources'],legacy=d['prior'],
  scores=meta,order_digests=orders,independent_evaluation='closed')
 print('validated',len(orders),'orders',len(d['q']),'queries',meta,host(),nbytes())
if __name__=='__main__':main()
