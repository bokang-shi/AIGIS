"""Additional experimental rankings with a deadline for low-prevalence nominations.

The static counts were produced by two fixed historical screens. Inference
does not estimate this prior from a new batch or reference collection.
"""
from ensemble_service18 import Ensemble as Base,INDEPENDENT,JOINT,agree,require,np
import series_rare_api18 as rare
import series_rare18
OPTIONS={'protected':{'pair':'pair_local','full':'full_local','committee':'committee_local'},
         'explore':{'strict':'strict_local','evidence':'evidence_local'},
         'agreement':{'peers':'peers','endorsed':'endorsed'},'broad_spare':{'peers':'peers','endorsed':'endorsed'}}
class Ensemble(Base):
 def __init__(self,parent,path,release):
  super().__init__(parent,path,release)
  prior=parent.individual.prior
  self.rarity=rare.prepare(prior['site_counts'],prior['cover_standard_counts'])
 def forecast(self,p,*,reference=None,independent=True):
  z,obs,trace=super().forecast(p,reference=reference,independent=independent)
  mask=~self.known
  for anchor,views in z.items():
   local=anchor in INDEPENDENT
   for key,name in OPTIONS[anchor].items():
    origin=views[key if local else 'base']
    result=series_rare18.apply(origin,{name:views[name]},mask,self.rarity)[name]
    for mode in ('deadline','fixed'):
     value=result[mode]
     agree(origin,self.known,value)
     if not local:
      ignore=[j for j,i in enumerate(p['batch']['position'])if obs[anchor][i]['trust']<=0]
      require(np.array_equal(origin[ignore],value[ignore]),'Ineligible peer change')
     views[name+'_'+mode]=value
  return z,obs,trace
 def deliver(self,p,forecasts,anchor,policy):
  require(anchor in OPTIONS,'Unknown research task')
  if not policy.endswith(('_deadline','_fixed')):return super().deliver(p,forecasts,anchor,policy)
  require(policy.rsplit('_',1)[0]in OPTIONS[anchor].values(),'Unsupported aggregation')
  values,observed,trace=forecasts
  if not values:return super().deliver(p,forecasts,anchor,'base')
  # All original evidence is retained in its option. Map the requested
  # order through the parent's validated metadata builder on a private view.
  target=policy.rsplit('_',1)[0]
  alt=dict(values);prev=values[anchor][target]
  alt[anchor]={**values[anchor],target:values[anchor][policy]}
  results=super().deliver(p,(alt,observed,trace),anchor,target)
  for j,i in enumerate(p['batch']['position']):
   row=results[i];row['options'][target]=self.parent.service.acc[prev[j]].tolist()
   require(row['order']==row['options'][policy],'Selected option mismatch')
   for r in row['ranked']:
    t=r['reviewed_index'];off=not r['direct_historical_support']
    r['low_nomination_count']=bool(off and self.rarity[t]>0)
  return results
