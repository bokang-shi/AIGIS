"""Paired, reference-only double-cold contrasts. Condition on frozen forecasts."""
from split18 import *
import argparse
def influence(y,x):
 # Derivatives wrt individual observation weights, including ties.
 order=np.argsort(-x,axis=0,kind='stable')
 obs=y[order].astype('d');n,p=len(y),int(y.sum());m=x.shape[1]
 assert 0<p<n
 result=np.zeros((n,m,2),'d')
 def right_wins(left,right):
  a=np.sort(right)
  return .5*(np.searchsorted(a,left,'left')+np.searchsorted(a,left,'right'))/len(a)
 for j,a in enumerate(x.T):
  hit=y==1
  for g,z in ((hit,a),(~hit,-a)):
   win=right_wins(z[g],z[~g])
   result[g,j,0]=(win-win.mean())/len(win)
  ix=order[:,j];v=a[ix];positive=obs[:,j]
  _,g,count=np.unique(-v,return_counts=True,return_inverse=True);g=g.ravel()
  mass=np.bincount(g,weights=positive,minlength=len(count))
  total=count.cumsum();pr=mass.cumsum()/total
  avg=mass@pr/p
  rev=lambda v:np.cumsum(v[::-1])[::-1]
  u=(positive*(pr[g]-avg+rev(mass/total)[g])-rev(pr*mass/total)[g])/p
  result[ix,j,1]=u
 assert np.max(np.abs(result.sum(0)))<2.e-8
 return result
def verify_score():
 rng=np.random.default_rng(99134);x=rng.integers(-4,6,size=(103,4)).astype('d');y=rng.integers(0,2,len(x))
 def weighted(ix,j):
  z=np.ones(len(x));z[ix]+=j
  h=x[:,None,:]>=x[None,:,:]
  a=np.einsum('ijk,i->jk',h,z*y)
  b=np.einsum('ijk,i->jk',h,z)
  ap=(z*y)@(a/b)/np.sum(z*y)
  h=(h+(x[:,None,:]>x[None,:,:]).astype('f'))*.5
  auc=(z*(1-y))@np.einsum('ijk,i->jk',h,z*y)/(np.sum(z*y)*np.sum(z*(1-y)))
  return np.stack([auc,ap],1)
 truth=weighted(0,0)
 np.testing.assert_allclose(truth,coldmetric.curves(y,x).T)
 d=influence(y,x)
 for i in (0,5,7,9,55,76,102):
  numeric=(weighted(i,1.e-5)-weighted(i,-1.e-5))/(2.e-5)
  np.testing.assert_allclose(d[i],numeric,atol=2.e-9)
def scatter(category,wt):
 _,idx=np.unique(category,return_inverse=True)
 n=idx.max()+1
 z=np.zeros((n,*wt.shape[1:]),'d')
 np.add.at(z,idx.ravel(),wt)
 return np.sum(z*z,axis=0)*n/(n-1)
def receipt(root,tag,k):
 doc=load(root/'journal'/(tag+'.json'))
 paths={key.replace(chr(92),'/'):h for key,h in doc['files'].items()}
 path=next(x for x in paths if x.endswith('/'+k));assert path.split('/')[0]in ('results','publication')
 base=root.parent if root.name=='publication'else root
 f=base/path;assert sha(f)==paths[path],f
 return read(f),paths[path]
def history(z,name,seed,conditional):
 ident=f'{name}_{seed}';c=Path(os.environ['CZ'])
 h,digest=receipt(c,'readout_'+ident,'oof/'+ident+'.npz')
 rec={'history':digest}
 assert np.array_equal(z['fold'],h['fold'])
 base=dict(zip(h['names'],h['x'].T))
 np.testing.assert_allclose(z['primary'],base['primary'],rtol=1.e-6,atol=1.e-7)
 out={k:base[k] for k in ('primary','static','equal_fusion')}
 assert np.isfinite(h['sim']).all()and np.isfinite(h['fam']).all()
 for fam in ['bridge','copula']+(['conditional']if conditional else []):
  p=R/'publication'if fam=='copula'else R/'workstation/publication'
  tag=fam+'_'+ident
  a,rec[fam]=receipt(p,tag,'crossed/'+tag+'.npz')
  assert np.array_equal(z['fold'],a['fold'])
  scores=score(z,a['x'])
  np.testing.assert_allclose(scores,a['metrics'],atol=1.e-9,equal_nan=True)
  for key,v in zip(a['names'],a['x'].T):
   if key in ('primary','static'):
    np.testing.assert_allclose(v,z[key],rtol=1.e-6,atol=1.e-7)
   else:out[fam+'_'+key]=v
 ref=base['primary'if name=='bindingdb'else'equal_fusion']
 out['inc_plus_preference']=ref+.58*out['bridge_contrast_mean']
 out['inc_plus_context']=ref+.58*out['bridge_signed_mean']
 out['inc_plus_distribution']=ref+.35*out['copula_complete']
 if conditional:
  out['inc_plus_conditional']=ref+.45*out['conditional_conditional_mean']
  out['inc_plus_observed']=ref+.45*out['conditional_observed_mean']
  out['inc_plus_noise']=ref+.45*out['conditional_noise_mean']
  out['inc_plus_both']=ref+.29*out['bridge_contrast_mean']+.225*out['conditional_conditional_mean']
 return out,h,rec
def run(name,conditional):
 cells0=[];groups=[];by_seed=[];summary=[];contrast=[];wt=[];scores=[];sources={}
 names=None
 for seed in SEEDS:
  z,h=inputs(name,seed,raw=False)
  out,record,rec=history(z,name,seed,conditional)
  sources[str(seed)]={**rec,'data':h}
  if names is None:names=list(out)
  assert names==list(out)
  x=np.column_stack(list(out.values())).astype('d')
  assert np.isfinite(x).all()
  vals=score(z,x);y=z['y'];f=z['fold']
  assert np.isfinite(vals[:,:,:2]).all()
  scores.append(np.nanmean(vals,axis=0));raw=np.zeros((*x.shape,2),'d')
  for ci,r,q in cells(z,seed):
   raw[q]=influence(y[q],x[q])/16
   for k,method in enumerate(names):
    cells0.append(dict(dataset=name,seed=seed,cell=ci,method=method,n=len(q),positive=int(y[q].sum()),**dict(zip(METRICS,vals[ci,k]))))
  wt.append(raw)
  for key,a in zip(names,scores[-1]):
   by_seed.append(dict(dataset=name,seed=seed,allocation='initial'if seed in SEEDS[:4]else'repeated',method=key,**dict(zip(METRICS,a))))
  far=record['sim']<=np.quantile(record['sim'],.35);remote=record['fam']<=np.quantile(record['fam'],.35)
  for key,keep in [('chemical_far',far),('sequence_far',remote),('both_far',far&remote),('both_near',~(far|remote))]:
   sm=[];n=0
   for ci in range(16):
    sel=keep&(f==ci)
    if min(np.bincount(y[sel],minlength=2))<5:continue
    n+=sel.sum();sm.append(coldmetric.curves(y[sel],x[sel]).T)
   if not sm:continue
   impact=np.mean(sm,axis=0)
   for j,method in enumerate(names):
    groups.append(dict(dataset=name,seed=seed,stratum=key,cells=len(sm),n=n,method=method,auc=impact[j,0],ap=impact[j,1],
      gap=impact[j,0]-impact[names.index('primary'if name=='bindingdb'else'equal_fusion'),0]))
  stamp(name,seed,round(scores[-1][0,0],6))
 all_scores=np.stack(scores);mu=np.mean(all_scores,axis=0);w=np.mean(wt,axis=0)
 for j,k in enumerate(names):
  summary.append(dict(dataset=name,method=k,n=len(y),positive=int(y.sum()),**dict(zip(METRICS,mu[j]))))
 for base in ['primary','equal_fusion','bridge_exposure_mean']+(['conditional_observed_mean','inc_plus_observed']if conditional else[]):
  b=names.index(base);delta=all_scores-all_scores[:,b:b+1]
  influence_delta=w-w[:,b:b+1]
  pairs=(z['dc'].astype('i8')-int(z['dc'].min()))*(int(np.ptp(z['tc']))+1)+z['tc']
  vx,vy,vxy=[scatter(k,influence_delta)for k in (z['dc'],z['tc'],pairs)]
  # Also show a conservative band at least as broad as either single axis.
  spread=np.sqrt(np.maximum(np.maximum(vx,vy),vx+vy-vxy))*1.96
  for j,method in enumerate(names):
   row=dict(dataset=name,method=method,comparison=base)
   for key,value in zip(METRICS,delta[:,j].mean(0)):row['delta_'+key]=value
   for k,key in enumerate(METRICS[:2]):
    avg=delta[:,j,k].mean()
    row.update({key+'_wins':int((delta[:,j,k]>0).sum()),key+'_first4':delta[:4,j,k].mean(),key+'_last2':delta[4:,j,k].mean()})
    for axis,se in [('chemical',1.96*np.sqrt(vx)),('protein',1.96*np.sqrt(vy)),('conservative',spread)]:
     row[key+'_'+axis+'_low']=avg-se[j,k];row[key+'_'+axis+'_high']=avg+se[j,k]
   contrast.append(row)
 return [summary,by_seed,groups,cells0,contrast],sources
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--conditional',action='store_true');parser.add_argument('--test',action='store_true')
 a=parser.parse_args();verify_score()
 if a.test:stamp('paired influence checks passed');return
 assert SCOPE=='publication'and not LOCAL
 root=F/'crossed'/('likelihood'if a.conditional else'comparison')
 version='cold_comparison_'+root.name
 if (J/(version+'.json')).exists():verified(version);return
 results={};sources={}
 for name in TAGS:
  results[name],sources[name]=run(name,a.conditional)
 paths=[]
 for i,group in enumerate(['summary','allocations','subgroups','cells','contrasts']):
  f=root/(group+'.tsv');table(f,[r for tag in TAGS for r in results[tag][i]]);paths.append(f)
 done(version,paths,inputs=sources,conditional=a.conditional,weights='equal 16 intersections then equal 6 allocations',uncertainty='paired, clustered, conditional on scores')
if __name__=='__main__':main()
