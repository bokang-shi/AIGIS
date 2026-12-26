"""Preserve infrequent positions while applying an existing five-model pair.

No files, labels or dataset memberships are read. Use one incoming ten-item
order after any intended temporal interleaving. Only its already admitted
unfamiliar identities compete with one another. Predictions on a Joint
Prediction anchor remain Joint under every added rule.
"""
import numpy as np
import series_rare18 as rare
import series_route_api18 as service

def prepare(site_counts,cover_standard_counts):
 """Returns the historical infrequency prior, reusable across calls."""
 return rare.rarity(np.asarray(site_counts),np.asarray(cover_standard_counts))

def reassign(order,risk,direct,articles,shared,standard,prior,*,context=None):
 """Pure final orders from aligned semantic permutations.

 order, direct and articles are [n,10] integer zero-based reviewed rows.
 risk is True for each of 18,836 receptors lacking dated support.
 shared, standard are the focal [n,3+] shared and site nominations.
 prior is the output of prepare for the frozen historical counts.
 With no context the sole local branch uses each query separately.
 Supplying screened context adds peers and endorsed Joint Prediction.
 """
 order=np.asarray(order);risk=np.asarray(risk)
 service.require(risk.shape==(20429,)and risk.dtype==bool and risk.sum()==18836,'Incorrect historical support mask')
 paths=service.reassign(order,risk,np.asarray(direct),np.asarray(articles),np.asarray(shared),np.asarray(standard),context=context)
 use=('local',)if context is None else ('local','peers','endorsed')
 controlled=rare.apply(order,{k:paths[k]for k in use},risk,np.asarray(prior))
 return {k+'_'+mode:v[mode]for k,v in controlled.items()for mode in ('deadline','fixed')}

def predict(order,risk,factors,shared,standard,prior,*,origin=None,context=None):
 """Use semantic factors aligned locally or indexed by optional origin.

 As in series_route_api18, origin indexes molecular projections only.
 context['origin'] independently indexes the screened library, with its
 own grouping and eligible reference support. Multi-query references
 are never inferred from physical input row order.
 """
 order=np.asarray(order);risk=np.asarray(risk)
 service.require(order.ndim==2 and len(order)>0 and order.shape[1]==10,'Invalid anchor')
 service.routing.valid(order,20429,len(order),10)
 ix=np.arange(len(order))if origin is None else np.asarray(origin)
 service.require(ix.shape==(len(order),)and ix.dtype.kind in 'iu'and ix.min()>=0,'Invalid projection alignment')
 service.require(all(k in factors and len(factors[k])==5 for k in service.FAMILIES),'Expected five frozen replicas per family')
 direct,articles=service.heads(factors,ix,order,risk)
 return reassign(order,risk,direct,articles,shared,standard,prior,context=context)

