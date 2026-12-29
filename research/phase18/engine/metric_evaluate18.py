"""Paired late-development diagnostics, kept separate from label-free fitting."""
from atlas_assess18 import population,performance,paired
from paths18 import *
from metric_network18 import priorities
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'registry/geometry/contact23'))
from fusion23 import first
def panel(name):
 truth,filters=population(name)
 f=O/'role/cohort_93451'/(name+'.npz')
 rec=verified('role_rank_cohort_93451',False);assert rec['files'][str(f.relative_to(R))]==sha(f)
 pos=read(f,'origin')['origin']
 keep=filters.get('identity',filters['date'])&np.isin(truth['q'],pos)
 if name=='supported_late':assert (len(pos),len(np.unique(truth['q'][keep])),truth['y'][keep].sum())==(45100,45100,43699)
 else:assert len(np.unique(truth['q'][keep]))==2651
 return truth,keep,pos
def controls(name):
 chem=read(O/'staged'/(name+'.npz'),'chemical_combined','chemical_sharp','query_origin')
 assert np.array_equal(chem['query_origin'],np.arange(len(chem['query_origin'])))
 return chem
def classify(ids,valid,scores,backup):
 ix=np.argsort(-np.where(valid,scores,-1.e6),axis=1,kind='stable')[:,:10]
 r=np.take_along_axis(ids,ix,axis=1)
 return first(np.column_stack([r,backup]))
def decision(rows,chem,steps=(2,5,9)):
 for step in steps:
  for mode,x in priorities(rows['pred'+str(step)]).items():
   yield mode+'_'+str(step),classify(rows['ids'],rows['valid'],x,chem['chemical_combined'])
def selectivity(d,keep,ids,valid,head):
 q=d['q'][keep];t=d['t'][keep];y=d['y'][keep]
 m=(ids[q]==t[:,None])&valid[q]
 take,loc=np.nonzero(m)
 sc=head[q[take],loc,2].astype('f');y0=y[take]
 a=int(y0.sum());b=len(sc)-a
 assert len(take)==len(np.unique(take))and a>0 and b>0
 auc=float((rankdata(sc)[y0==1].sum()-a*(a+1)/2)/(a*b))
 # Ties contribute one half. Only compare pairs within the same molecule.
 j=q[take];ar=np.bincount(j,weights=y0);wr=np.bincount(j,weights=1-y0)
 u=np.flatnonzero((ar>0)&(wr>0));i=np.flatnonzero(y0==1);k=np.flatnonzero(y0==0)
 r=np.argsort(j[k],kind='stable');k=k[r]
 start=np.searchsorted(j[k],j[i]);cnt=np.searchsorted(j[k],j[i],side='right')-start
 left=np.repeat(i,cnt)
 right=k[np.arange(len(left))+np.repeat(start-np.r_[0,cnt.cumsum()[:-1]],cnt)]
 assert len(u)>0 and np.array_equal(j[left],j[right])
 obs=(sc[left]>sc[right]).astype('f')+.5*(sc[left]==sc[right])
 return dict(n_active=a,n_weak=b,sign_auc=auc,pairwise=np.mean(obs),pairs=len(obs),mixed=len(u),mixed_macro=(np.bincount(j[left],weights=obs)[u]/(ar*wr)[u]).mean())
def score(label):
 tag='dual_readout_'+label
 if (J/(tag+'.json')).exists():verified(tag);return
 rec=verified('dual_metric_'+label)
 name='supported_late';f=O/'metric'/label/(name+'.npz')
 z=read(f);d,keep,pos=panel(name);chem=controls(name)
 assert np.array_equal(z['origin'],chem['query_origin'])
 rows=[];sign=[]
 for step in (2,5,9):
  sign.append(dict(model=label,epoch=step,**selectivity(d,keep,z['ids'],z['valid'],z['pred'+str(step)])))
 ref,base,ok=performance(d,keep,chem['chemical_combined'])
 candidates={'chemical_combined':chem['chemical_combined'],'chemical_sharp':chem['chemical_sharp']}
 candidates.update(dict(decision(z,chem)))
 for method,pred in candidates.items():
  x,ap,valid=performance(d,keep,pred)
  assert np.array_equal(valid,ok)
  rows.append(dict(model=label,method=method,**x,delta_map=x['map10']-ref['map10'],
    active_delta=x['active_hits']-ref['active_hits'],weak_delta=x['weak_hits']-ref['weak_hits']))
  if method.endswith(('_2','_9'))and method.startswith(('active','mixed','sign','consensus','stable')):
   print(method,round(x['map10'],6),x['active_hits'],x['weak_hits'],flush=True)
 a=F/'metric'/(label+'.tsv');b=F/'metric'/(label+'_sign.tsv');table(a,rows);table(b,sign)
 print(max(rows[2:],key=lambda r:r['map10']),flush=True)
 done(tag,[a,b],test='Late supported, contact-identity screened',source=sha(Path(__file__)),model=rec['spec'])
if __name__=='__main__':
 for label in sys.argv[1:]:score(label)
