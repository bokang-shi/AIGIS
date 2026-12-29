"""Open-catalogue Independent Prediction after conditional receptor-chemistry training."""
from assay_policy18 import MODES,routes
from metric_light18 import panel,performance,paired,controls,population
from metric_merge18 import models,blend
from paths18 import *
import gc,collections
def proposals(name,origin):
 sig={};ranks={};codes={}
 # The original positions, including application-ineligible substances,
 # never supply a feature. Every source is individually addressed.
 z=models(name,np.arange(len(controls(name)['query_origin'])))
 _,heads,row=next(x for x in blend(z)if x[0]=='committee')
 ids=z[0]['ids'];valid=z[0]['valid'];del z
 for k in MODES:
  key=k+'_88391';job='cross_inference_'+key+'_'+name
  doc=verified(job,False);codes[job]=sha(J/(job+'.json'))
  f=O/'cross_assay'/key/(name+('_18'if k=='assay'else'_2')+'.npz')
  assert sha(f)==doc['files'][str(f.relative_to(R))]
  v=read(f,'conditional','supported')
  slot=np.zeros((*valid.shape,4),dtype='f2');slot[valid]=v['conditional']
  sig[k]=slot[origin];ranks[k]=v['supported'][origin]
 return sig,ranks,heads[origin],row[origin],ids[origin],valid[origin],codes
def run(name):
 task='assay_merge_'+name
 if (J/(task+'.json')).exists():verified(task);return
 assert LOCAL and SCOPE=='publication'
 t=time.time();known=read(A/'date/deploy/common.npz','group')['group']==2
 job='independent_shrinkage_'+name
 verified(job)
 keys=('all_base','sign_base','all_projection_toward','sign_projection_toward')
 b=read(O/'independent_structure'/('integrated_'+name+'.npz'),'origin',*keys)
 ix=b.pop('origin');sig,ranks,heads,query,ids,valid,codes=proposals(name,ix)
 codes[job]=sha(J/(job+'.json'))
 chem=controls(name)['chemical_combined']
 assert np.array_equal(known[ids[valid]],np.ones(valid.sum(),bool))
 results=collections.defaultdict(list)
 for i in range(0,len(ix),768):
  s=slice(i,i+768)
  for label,order in routes({k:b[k][s]for k in b},known,ids[s],valid[s],heads[s],query[s],chem[ix[s]],
    {k:v[s].astype('f')for k,v in sig.items()},{k:v[s]for k,v in ranks.items()}):
   results[label].append(order.astype('i2'))
  if i%15360==0:stamp(name,'decisions',i,len(results),round(time.time()-t,2))
 orders={k:np.concatenate(v)for k,v in results.items()};del results
 for k in keys:
  out=orders['native_'+k.replace('_projection_toward','_prior')]
  assert np.array_equal(out,b[k])
 retain=[k for k in orders if k.startswith(('native_','main_','balanced_','spread_','anchored_','early_','aggressive_','placebo_','strict_','consensus_'))]
 a=O/'cross_assay'/('integrated_'+name+'.npz')
 save(a,origin=ix,**{k:orders[k]for k in retain})
 d,keep,pos=panel(name);assert np.array_equal(ix,pos)
 metrics=[];uncertainty=[]
 for label,mask in ([('screened',keep),('hard',keep&population(name)[1]['hard'])]if name=='offaxis'else[('screened',keep)]):
  ref=None
  for key,order in orders.items():
   if 'restricted'in key and name!='supported_late':continue
   full=chem.copy();full[ix]=order
   score,ap,valid=performance(d,mask,full)
   if key=='native_all_base':ref=ap
   metrics.append(dict(panel=name,scope=label,variant=key,**score))
   if key in ('spread_all_prior_sure','main_all_prior','anchored_all_prior_sure','spread_all_prior','balanced_all_prior_shield','early_all_prior_sure','consensus_all_prior_sure','main_all_prior_sure'):
    uncertainty.append(dict(panel=name,scope=label,variant=key,reference='native_all_base',**paired(d,ap,ref,valid)))
 f=F/'cross_assay'/('integrated_'+name+'.tsv');g=f.with_name('intervals_'+name+'.tsv')
 table(f,metrics);table(g,uncertainty)
 done(task,[a,f,g],inputs=codes,source=sha(Path(__file__)),policy=sha(Path(__file__).with_name('assay_policy18.py')),seconds=time.time()-t)
if __name__=='__main__':
 for name in ('offaxis','supported_late'):run(name);gc.collect()
