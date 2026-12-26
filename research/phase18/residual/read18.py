"""Assess previously issued first-position decisions on the registered forward period."""
from paths18 import *
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from scipy.special import expit
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'rolling'))
import cost18 as cs
import sign18 as op
DST=H/'results';BASE=R/'residual'
def auc(y,s):
 n=y.sum();m=len(y)-n
 if n*m==0:return np.nan
 return float((rankdata(s)[y==1].sum()-n*(n+1)/2)/(m*n))
def sample(g,mask):
 tags,i,c=np.unique(g[mask],return_inverse=True,return_counts=True);i=i.ravel()
 rng=np.random.default_rng(140495)
 w=rng.multinomial(len(c),np.ones(len(c))/len(c),size=3000).astype('f')
 return i,w,w@c
def range0(d,b,scale=1):
 idx,w,n=b
 v=np.bincount(idx,weights=d,minlength=w.shape[1])
 est=w@v/n*scale
 lo,hi=np.quantile(est,[.025,.975])
 return float(np.mean(d)*scale),lo,hi
def study():
 lock=verified('residual_first')
 assert lock['feature']==sha(H/'sign18.py')and lock['plan']==sha(H/'PLAN.md')
 for m,k in lock['models'].items():
  tag='residual_trees_'+m
  assert sha(J/(tag+'.json'))==k
  verified(tag)
 z=read(BASE/'first.npz');scores=read(BASE/'probability.npz')
 row=z.pop('row');veto=z.pop('veto')
 assert np.array_equal(row,scores.pop('row'))
 issued=read(R/'renewal/neighbour.npz','real_id')['real_id'][-len(row):]
 rows=[];responses=[];effects=[];front=[];ceilings=[];trade=[];groups=[]
 for panel,a,keys,previous,current in cs.latest():
  j=a.locations;yy=a.y.astype(int)*2-1
  assert np.array_equal(a.lookup,row[j])and np.array_equal(current,z['reference'][j])
  q=a.q;t=a.t;n=a.n
  prior=cs.lookup(q,t,yy,previous);y=cs.lookup(q,t,yy,current)
  active=y>0;weak=y<0
  pos=a.count>0;both=active.any(1)&weak.any(1)
  priorhit=prior[:,0];start=y[:,0]
  def preferences(sign):
   h=sign>0;w=sign<0;pair=h.sum(1)*w.sum(1)
   num=(w*h.cumsum(1)).sum(1)
   return num/pair.clip(1)
  flag=keys['historical_updated']|keys['newly_measured']
  counts=cs.lookup(q,t,flag.astype('i4'),current)
  ceilings.append(dict(panel=panel,n=n,positive=int(pos.sum()),changed=(current[:,0]!=previous[:,0]).sum(),
    active=(start>0).sum(),weak=(start<0).sum(),mixed=both.sum(),active_can_promote=((start<=0)&active.any(1)).sum(),
    weak_with_active=((start<0)&active.any(1)).sum(),weak_without_active=((start<0)&~active.any(1)).sum(),
    new_weak_mixed=((start<0)&(priorhit==0)&active.any(1)).sum(),new_weak_no_alt=((start<0)&(priorhit==0)&~active.any(1)).sum(),
    active_to_weak=((priorhit>0)&(start<0)).sum(),weak_to_active=((priorhit<0)&(start>0)).sum(),
    missing_to_active=((priorhit==0)&(start>0)).sum(),active_to_missing=((priorhit>0)&(start==0)).sum(),
    veto=veto[j].sum(),recent_leaders=counts[:,0].sum()))
  cp=sample(a.component,pos);full=sample(a.component,np.ones(n,bool))
  mix=sample(a.component,both)if both.any()else None
  metrics={}
  for key,o in z.items():
   orders=o[j]
   assert np.array_equal(np.sort(orders,1),np.sort(current,1))
   labels=cs.lookup(q,t,yy,orders);end=labels[:,0]
   h=labels>0;w=labels<0
   credit=(h*h.cumsum(1)/np.arange(1,11)).sum(1)/a.count.clip(1)
   pref=preferences(labels)
   metrics[key]=(credit,h[:,0].astype(float),w[:,0].astype(float),pref)
   table0=dict(panel=panel,policy=key,changed=(orders[:,0]!=current[:,0]).sum(),map10=credit[pos].mean(),hit1=h[pos,0].mean(),
      active1=h[:,0].sum(),weak1=w[:,0].sum(),active=h.sum(),weak=w.sum(),mixed_n=both.sum(),preference=pref[both].mean()if both.any()else None)
   for r,i in [('active',1),('weak',-1),('unknown',0)]:
    for d,b in [('active',1),('weak',-1),('unknown',0)]:
     if i!=b:table0[r+'_to_'+d]=((start==i)&(end==b)).sum()
   assert table0['active1']==(start>0).sum()+table0['weak_to_active']+table0['unknown_to_active']-table0['active_to_weak']-table0['active_to_unknown']
   rows.append(table0)
  if panel=='supported_late':
   for key,m in metrics.items():
    if key=='reference':continue
    for ref in ['reference']+(['exchange__'+key.split('__')[1],'exposure__'+key.split('__')[1]]if key.startswith('full__')else []):
     records=dict(panel=panel,policy=key,against=ref)
     for ep,k,mask,samp,scale in [('map10',0,pos,cp,1),('active1',1,pos,cp,pos.sum()),('weak1',2,np.ones(n,bool),full,n),('preference',3,both,mix,1)]:
      d=m[k]-metrics[ref][k]
      u=range0(d[mask],samp,scale)
      records.update(zip((ep,ep+'_low',ep+'_high'),u))
     effects.append(records)
    if key.startswith('full__'):
     for role,mask in [('with_both',both),('without_both',~both),('newly_focused',priorhit==0),('historical_active',priorhit>0),('historical_weak',priorhit<0)]:
      t0=mask&pos
      trade.append(dict(panel=panel,policy=key,group=role,n=mask.sum(),positive=t0.sum(),map10=(m[0]-metrics['reference'][0])[t0].mean(),
        active1=(m[1]-metrics['reference'][1])[mask].sum(),weak1=(m[2]-metrics['reference'][2])[mask].sum()))
  eligible=issued[j]
  joined=eligible[q]==t[:,None]
  right=joined.any(1)&~veto[j][q]
  at=np.argmax(joined[right],axis=1)
  q0=q[right];t0=t[right];y0=a.y[right]
  top=current[q0,0]==t0;ten=(current[q0]==t0[:,None]).any(1)
  for scope,mask in [('all_finalists',np.ones(len(y0),bool)),('current_ten',ten),('current_first',top)]:
   for mode in op.VARIANTS:
    pred=scores[mode+'__response'][j[q0],at]
    ind=np.flatnonzero(mask)
    valid=y0[ind]
    for by,h in [('protein',t0),('paper_target',t0+a.paper[q0].astype('i8')*20429)]:
     subset=h[ind];gr=[]
     for val in np.unique(subset):
      loc=ind[subset==val];lab=y0[loc]
      if lab.min()==lab.max():continue
      result=auc(lab,pred[loc])
      gr.append(result)
      groups.append(dict(panel=panel,scope=scope,model=mode,by=by,group=val,n=len(lab),yes=lab.sum(),auc=result))
     responses.append(dict(panel=panel,scope=scope,model=mode,by=by,n=len(valid),active=valid.sum(),weak=(1-valid).sum(),
       overall=auc(valid,pred[ind])if valid.min()!=valid.max()else None,mixed_groups=len(gr),equal_group_auc=np.mean(gr)if gr else None,
       brier=np.square(pred[ind]-valid).mean()))
 tables=dict(ceilings=ceilings,rates=rows,trade=trade,effects=effects,conditional=responses,groups=groups)
 for k,v in tables.items():table(DST/(k+'.tsv'),v)
 write(DST/'receipt.json',dict(inputs=sha(J/'residual_first.json'),code=sha(Path(__file__)),development=sha(H.parent/'rolling/cost18.py'),
   source=sha(H.parent/'registry/forward_union/assessment.py'),tables={k:sha(DST/(k+'.tsv'))for k in tables}))
if __name__=='__main__':
 with threadpool_limits(1):study()
