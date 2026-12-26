"""Verify all 216 fitted heads, then score the grouped public development predictions."""
import learn18 as tr
from bank18 import *
import policy18
from scipy.special import expit
from scipy.stats import rankdata
import gc
sys.path.insert(0,str(BASE/'fixed'))
import earlier_trial18 as previous
import bench
def scores(m,z):
 out={k:np.full((COUNT,WIDTH),np.nan,'d')for k in tr.HEADS}
 _,x,features=tr.frame(m)
 checks=[];drift=0.;keys={}
 for fold in tr.FOLDS:
  name='estimate_'+m+'_'+str(fold)
  body=bind(name)
  assert body['code']==sha(HERE/'learn18.py') and body['geometry']==sha(stampfile('geometry'))
  assert body['registration']==EARLY and body['label_packet']==DEV
  keys[name]=sha(stampfile(name))
  h=read(ROOT/'models'/(name+'.npz'))
  test=h['test'];train=h['training']
  assert np.array_equal(test,np.flatnonzero(z['fold']==fold))
  assert np.array_equal(train,np.flatnonzero(z['clean']&(z['fold']!=fold)))
  for col in ('cluster','groups'):assert np.intersect1d(z[col][test],z[col][train]).size==0
  assert np.array_equal(features,h['features'])
  new=x[(test[:,None]*WIDTH+np.arange(WIDTH)).ravel()]
  for head in tr.HEADS:
   seeds=[]
   for s in tr.SEEDS:
    key=head+'_'+str(s)
    model=tr.lgb.Booster(model_str=h['model_'+key].item().decode('utf8'))
    assert model.num_trees()==body['hyperparameters'][key]['trees']
    pred=model.predict(new,raw_score=True,num_threads=1).astype('f').reshape(-1,WIDTH)
    np.testing.assert_array_equal(pred,h[key])
    err=np.max(np.abs(pred-h[key]))
    drift=max(drift,err)
    checks.append(dict(mode=m,fold=fold,head=head,seed=s,columns=len(features),train=len(train),eval=len(test),rows=len(new),trees=model.num_trees(),drift=err))
    seeds.append(pred.astype('d'))
   out[head][test]=np.mean(seeds,axis=0)
  del new,h;gc.collect()
 assert all(np.isfinite(k).all()for k in out.values())
 return out,checks,keys
def auc(y,v):
 y=y.astype(bool);p=np.flatnonzero(y);n=np.flatnonzero(~y)
 assert len(p)and len(n)
 def compare(a,b):
  b=np.sort(b)
  return (np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/(2.*len(b))
 vp=compare(v[p],v[n]);vn=1.-compare(v[n],v[p])
 estimate=vp.mean()
 np.testing.assert_allclose(estimate,vn.mean())
 u=np.empty(len(y))
 u[p]=(vp-estimate)/len(p)
 u[n]=(vn-estimate)/len(n)
 return estimate,u
def head_tests(y,z,headmap):
 eligible=np.broadcast_to(z['clean'][:,None],y.shape)
 details=[]
 for k in ('measure','sign','ordered','combined'):
  a=eligible&(y!=0)if k=='sign'else eligible
  q,r=np.where(a);t=z['native'][q,r];g=z['groups'][q]
  hit=y[a]!=0 if k=='measure'else y[a]==1
  positive=np.bincount(t[hit],minlength=TT);other=np.bincount(t[~hit],minlength=TT)
  ids=np.flatnonzero((positive>0)&(other>0));order=np.argsort(t,kind='stable')
  first=np.searchsorted(t[order],np.arange(TT+1))
  masks=[order[first[i]:first[i+1]]for i in ids]
  def summarize(head):
   value=policy18.logp(head['measure'])+policy18.logp(head['sign'])if k=='combined'else head[k]
   b=value[a].astype('d')
   p=np.exp(b)if k=='combined'else expit(b)
   fn=np.where(hit,-np.log(p.clip(1.e-13)),-np.log((1.-p).clip(1.e-13)))
   estimate,u=auc(hit,b)
   macro=[]
   for sl in masks:
    ranks=rankdata(b[sl])
    n1=np.sum(hit[sl]);n0=len(sl)-n1
    macro.append((ranks[hit[sl]].sum()-n1*(n1+1)/2)/(n1*n0))
   return estimate,u,np.array(macro),fn
  assays={m:summarize(h)for m,h in headmap.items()}
  for m,(e,u,mac,fn) in assays.items():
   for alt in refs(m):
    if alt not in assays:continue
    control,v,macro,baseline=assays[alt]
    # Paired DeLong influence contributions clustered over chemistry groups.
    delta=e-control
    _,lo,hi=bench.ci((u-v)*len(u)+delta,g)
    d,lower,upper=bench.ci(mac-macro,ids)
    loss,l0,l1=bench.ci(fn-baseline,g)
    details.append(dict(head=k,mode=m,control=alt,positive=int(hit.sum()),negative=int((~hit).sum()),pairs=len(q),
      groups=np.unique(g).size,roc=e,base=control,delta=delta,lo=lo,hi=hi,protein=len(ids),
      macro=mac.mean(),macro_baseline=macro.mean(),change=d,macro_lo=lower,macro_hi=upper,
      logloss=fn.mean(),logloss_delta=loss,logloss_low=l0,logloss_high=l1))
 return details
def refs(m):
 return dict(nearest=['nearest'],prior=['nearest'],projection=['nearest','reassign'],
  reassign=['nearest'],integrated=['prior','broken','projection'],broken=['prior'])[m]
def rankings(z,headmap):
 out={};unchanged=~z['clean']
 for m,heads in headmap.items():
  v=policy18.raw(z,heads);native=v.pop('original')
  if out:assert np.array_equal(out['original'],native)
  else:out['original']=native
  for k,p in v.items():
   p[unchanged]=native[unchanged]
   assert np.all(np.diff(np.sort(p,axis=1),axis=1)>0)
   if k=='reorder':assert np.array_equal(np.sort(p,axis=1),np.sort(native,axis=1))
   out[m+'__'+k]=p
  # An individual query, an arbitrary permutation and a duplicated molecule
  # have the same scores and output in the replay adapter.
  for ix in (np.array([5]),np.array([670,30,470,670,13])):
   fit={k:z[k][ix]for k in ('native','activation','ranking','boost')}
   new=policy18.raw(fit,{k:x[ix]for k,x in heads.items()})
   for k,p in new.items():
    name='original'if k=='original'else m+'__'+k
    assert np.array_equal(p[z['clean'][ix]],out[name][ix][z['clean'][ix]])
 return out
def join(z,orders):
 a=previous.earlier_bank()
 assert np.array_equal(a['orig'],orders['original'])
 reg,late_ids=previous.references()
 assert late_ids.shape==(OFFSET,72)
 sources=dict(previous.OLD)
 late=reg['observed__enter']
 assert len(late)==OFFSET
 both=bench.bank(True)
 base=np.vstack((late,a['orig']))
 assert abs(bench.metrics(both,base)['map10'][both['n']>0].mean()-.7577923104863856)<1.e-12
 rows=[];paired=[];strata=[]
 scopes=previous.scopes(a,z)
 for name,order in orders.items():
  e=bench.row(a,name,order,scope='earlier',refname='original')
  rows.append(e)
  rows.append(bench.row(both,name,np.vstack([late,order]),base,scope='pooled',refname='observed'))
  if name=='original':continue
  m,k=name.split('__')
  for comp in refs(m):
   if comp==m:continue
   alt=comp+'__'+k
   paired.append(bench.row(a,name,order,orders[alt],scope='earlier',refname=alt))
  for label in ('clean','distant','novel','multiple','single','measured_weak','sparse','kinase','fold0','fold1','fold2','fold3'):
   if scopes[label].any():strata.append(bench.row(a,name,order,scope=label,mask=scopes[label],refname='original'))
 return rows,paired,strata,sources
def run(probe):
 if stampfile('study').exists():bind('study');return
 z=bank();y,old=tr.labels(z)
 outcomes=tr.targets(y,z['native'])
 if probe:
  h={m:{k:np.zeros_like(z['activation'])for k in tr.HEADS}for m in ['nearest','prior']}
  assert head_tests(outcomes,z,h)
  a,b,_,p=join(z,rankings(z,h))
  print(a[0]['map10'],a[1]['map10'],len(a),len(b),list(a[0]))
  return
 clocks=[];ledger={};heads={}
 for m in tr.MODES:
  heads[m],check,meta=scores(m,z);clocks+=check;ledger.update(meta)
  stamp('replayed',m,len(check))
 assert len(clocks)==216
 pred=rankings(z,heads);np.testing.assert_array_equal(pred['original'],old)
 perf=head_tests(outcomes,z,heads)
 rows,contrast,strata,sources=join(z,pred)
 out=ROOT/'forecasts.npz';compressed(out,**{m+'__'+k:x for m,h in heads.items()for k,x in h.items()})
 f=ROOT/'orders.npz';compressed(f,**pred)
 files=[out,f]
 for k,r in [('replay',clocks),('metrics',rows),('comparison',contrast),('roles',perf),('subgroups',strata)]:
  p=ROOT/'study'/(k+'.tsv');table(p,r);files.append(p)
 archive('study',files,code=sha(Path(__file__)),position=sha(HERE/'policy18.py'),checks=ledger,other_benchmark=sources,
     outcome_source=DEV,retained_unchanged=int((~z['clean']).sum()),plan=sha(HERE/'PLAN.md'))
if __name__=='__main__':run('--probe'in sys.argv)
