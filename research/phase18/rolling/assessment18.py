"""Open historical outcomes only after validation of the forecast receipts."""
from competition18 import *
from scipy.stats import t as student
DST=HERE/'results'
REPS=3000
def population(day):
 h=verified('rolling_lock_'+day)
 assert h['plan']==PLAN
 roster=verified('rolling_registration_'+day)
 for k,u in h['inputs'].items():assert rec('rolling_update_'+day+'_'+k)==u
 obj=read(P/day/'issued.npz')
 loc=obj.pop('test');group=obj.pop('group')
 known=obj.pop('known');seen=obj.pop('seen')
 d=bank.foundation(day+'/episodes','queries','first','pair','receptor','sign','novel')
 n=len(loc)
 assert n==roster['experiment']['eligible']==h['n']and (d['first'][loc]==int(day[:4])+2).all()
 ix=np.full(len(d['queries']),-1,'i4');ix[loc]=np.arange(n)
 mask=(ix[d['pair']]>=0)&(d['sign']>=0)
 q=ix[d['pair'][mask]];t=d['receptor'][mask].astype('i4');y=d['sign'][mask].astype('i4')*2-1
 assert np.isin(y,[-1,1]).all()and np.array_equal(np.unique(q),np.flatnonzero(np.bincount(q,minlength=n)))
 keys={'historical_updated':known[t]&seen[t],'historical_unchanged':known[t]&~seen[t],
       'newly_measured':~known[t]&seen[t],'still_unmeasured':~known[t]&~seen[t]}
 assert np.all(np.stack(list(keys.values()),0).sum(0)==1)
 for z in obj.values():
  assert z.shape==(n,10)and np.all(np.diff(np.sort(z,axis=1),axis=1)>0)and z.min()>=0 and z.max()<TARGETS
 positions={k:np.where(z[q]==t[:,None],np.arange(1,11),11).min(1)for k,z in obj.items()}
 return obj,positions,group,q,t,y,keys,roster['experiment']
def metrics(q,t,y,n,counts,order):
 matched=lookup(q,t,y,order)
 hit=matched>0;weak=matched<0
 ap=(hit*hit.cumsum(1)/np.arange(1,11)).sum(1)/counts.clip(1)
 return dict(map10=ap,hit1=hit[:,0].astype(float),recall10=hit.sum(1)/counts.clip(1),
    active=hit.sum(1),weak=weak.sum(1),weak1=weak[:,0].astype(float),hit10=hit.any(1).astype(float))
def analyze():
 rows=[];conditional=[];effects=[];records=[];identity=[];tables=[];raw={};pooled=[];largest=[]
 acc=read(A/'full/axis.npz','acc')['acc'].astype('U')
 for day in WINDOWS[1:]:
  raw[day]=rec('rolling_lock_'+day)
  x,positions,g,q,t,y,keys,reg=population(day)
  n=len(g);positive=y>0
  counts=np.bincount(q[positive],minlength=n)
  base=positions['reference']<11
  assert n==reg['eligible']
  masks={'all':np.ones(n,bool),'historical_only':~np.isin(np.arange(n),q[keys['newly_measured']|keys['still_unmeasured']]),
    'any_unfamiliar':np.isin(np.arange(n),q[keys['newly_measured']|keys['still_unmeasured']]),
    'multiple_active':counts>1}
  records.append(dict(**reg,positive_queries=np.sum(counts>0),active_test=positive.sum(),weak_test=(~positive).sum()))
  m={k:metrics(q,t,y,n,counts,z)for k,z in x.items()}
  assert np.array_equal(m['reference']['active'],np.bincount(q[base&positive],minlength=n))
  stamp(day,n,counts.sum(),len(g))
  for k,z in x.items():
   inside=positions[k]<11
   assert np.array_equal(m[k]['weak'],np.bincount(q[inside&~positive],minlength=n))
   for label,sub in keys.items():
    h=sub&positive
    row=dict(day=day,method=k,role=label,queries=len(np.unique(q[sub])),positive_queries=len(np.unique(q[h])),
      active_pairs=h.sum(),weak_pairs=(sub&~positive).sum(),proteins=len(np.unique(t[h])),returned_proteins=len(np.unique(t[h&inside])))
    for name,choice in [('active',h),('weak',sub&~positive)]:
     row.update({name+'_at10':(choice&inside).sum(),name+'_at1':(choice&(positions[k]==1)).sum(),name+'_gain':(choice&inside&~base).sum(),name+'_loss':(choice&~inside&base).sum()})
    conditional.append(row)
    if k=='challenger':
     for j in np.unique(t[sub]):
      a=(t==j)&sub
      identity.append(dict(day=day,role=label,acc=acc[j],active_pairs=(a&positive).sum(),weak_pairs=(a&~positive).sum(),
       active_before=(base&a&positive).sum(),active_after=(inside&a&positive).sum(),
       weak_before=(base&a&~positive).sum(),weak_after=(inside&a&~positive).sum(),
       gained=(a&positive&inside&~base).sum(),lost=(a&positive&~inside&base).sum(),
       weak1_before=(a&~positive&(positions['reference']==1)).sum(),weak1_after=(a&~positive&(positions[k]==1)).sum()))
  pooled.append((day,g,counts,m,masks))
 # Pool by molecule, with groups defined inside a window. No claim of independence between time points.
 merged={k:{name:np.concatenate([v[k][name]for _,_,_,v,_ in pooled])for name in m[k]}for k in m}
 allsub={k:np.concatenate([m0[k]for _,_,_,_,m0 in pooled])for k in masks}
 allcounts=np.concatenate([c for _,_,c,_,_ in pooled])
 groups=np.concatenate([a.astype('i8')+i*1000000 for i,(_,a,_,_,_)in enumerate(pooled)])
 for day,g,counts,m,masks in pooled+[('pooled',groups,allcounts,merged,allsub)]:
  for panel,sub in masks.items():
   pos=sub&(counts>0)
   for k,z in m.items():
    r=dict(day=day,method=k,scope=panel,n=int(sub.sum()),positive=int(pos.sum()),groups=len(np.unique(g[sub])),
      groups_positive=len(np.unique(g[pos])))
    for name,a in z.items():r[name]=a[sub].sum()if name in ('active','weak','weak1')else a[pos].mean()
    rows.append(r)
   if panel!='all':continue
   for ref in ('reference','recalibrated','exchange','unpaired','signed'):
    trials=(['challenger','signed','recalibrated','exchange','unpaired','response_cost','only_order','exposure']if ref=='reference'
            else ['signed']if ref in ('exchange','unpaired')else ['challenger'])
    for k in trials:
     for label,z in m[k].items():
      if label=='hit10':continue
      total=label in ('active','weak','weak1')
      use=sub if total else pos
      dif=(z-m[ref][label])[use]
      tags,j=np.unique(g[use],return_inverse=True);j=j.ravel()
      s=np.bincount(j,weights=dif);size=np.bincount(j)
      scale=use.sum()if total else 1.
      estimate=dif.mean()*scale
      loo=(dif.sum()-s)/(len(dif)-size)*scale
      # Paired cluster bootstrap, using a ratio of sums on each draw.
      # For count endpoints the effect is standardized to the original number of molecules.
      if (k in ('challenger','signed')and ref in ('reference','recalibrated'))or label=='map10':
       values=[];rng=np.random.default_rng(401891)
       for _ in range(REPS//100):
        pick=rng.integers(0,len(s),size=(100,len(s)))
        values.append(s[pick].sum(1)/size[pick].sum(1)*scale)
       lo,hi=np.quantile(np.concatenate(values),[.025,.975]);draws=REPS
      else:
       lo=hi=None;draws=0
      effects.append(dict(day=day,method=k,reference=ref,metric=label,delta=estimate,low=lo,high=hi,clusters=len(tags),
        draws=draws,lo_min=loo.min(),lo_max=loo.max(),positive_groups=(s>1e-12).sum(),negative_groups=(s< -1e-12).sum()))
      if k=='challenger'and ref=='reference'and label=='map10':
       for b in np.argsort(-abs(s))[:8]:
        largest.append(dict(day=day,cluster=tags[b],n=size[b],contribution=s[b]/len(dif),without=loo[b]))
 sheets=dict(metrics=rows,effects=effects,roles=conditional,rosters=records,proteins=identity,largest=largest)
 for k,a in sheets.items():table(DST/(k+'.tsv'),a)
 write(DST/'receipt.json',dict(forecasts=raw,test_sources={d:bank.PINS[bank.HOME+d+'/episodes.npz']for d in WINDOWS[1:]},
       plan=PLAN,code=sha(Path(__file__)),tables={k:sha(DST/(k+'.tsv'))for k in sheets},draws=REPS))
 for row in rows:
  if row['scope']=='all'and row['method']in ('reference','recalibrated','signed','challenger'):
   print(row['day'],row['method'],*[round(float(row[k]),6)for k in ('map10','hit1','recall10','active','weak','weak1')])
if __name__=='__main__':
 assert SCOPE=='publication'
 for d in WINDOWS[1:]:
  assert verified('rolling_lock_'+d)['plan']==PLAN
 analyze()
