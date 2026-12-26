"""Apply first-report semantic evidence to explicit supported-position anchors.

Dependencies: NumPy, series_route18, semantic_policy18. References and
positions come from the caller, not a stored development registration.
"""
import numpy as np
import series_route18 as routing
import semantic_policy18 as semantic
FAMILIES=('weighted_direct','weighted_articles')
LOCAL=routing.LOCAL
JOINT=routing.JOINT
def require(ok,msg):
 if not ok:raise ValueError(msg)
def heads(factors,origin,order,risk):
 """Each branch contains equally many model snapshots from the same release."""
 require(all(k in factors and len(factors[k])>0 for k in FAMILIES),'Missing projection family')
 require(len(factors[FAMILIES[0]])==len(factors[FAMILIES[1]]),'Unmatched model counts')
 for key in FAMILIES:
  for z in factors[key]:
   require(z['recipient'].shape==(20429,2,80)and z['molecule'].shape[1:]==(2,80),'Projection dimensions')
   require(z['bias'].shape==(20429,)and z['offset'].shape==(len(z['molecule']),)and z['scale'].shape==(2,),'Calibration dimensions')
   require(len(z['molecule'])>int(origin.max()),'Out-of-range projection')
 return tuple(semantic.predict(factors[k],origin,order,risk)for k in FAMILIES)
def reassign(order,risk,direct,articles,shared,standard,*,context=None):
 """Inputs contain ten IDs, same role mask. Shared and standard need three leading IDs.

 Context, if present, supplies peers [n,12], weights [n,12], shared and
 standard [m,>=3], origin [n] into those m rows, ancestry group [m] and
 unique screened reference representatives reps [r]. Members appearing
 under aliases must be folded upstream. Set group=None only when identity
 disjointness was established separately, as in a fixed prior collection.
 """
 require(shared.ndim==standard.ndim==2 and len(shared)==len(standard)==len(order),'Invalid molecular ballots')
 st=routing.state(order,direct,articles,risk,shared[:,:3],standard[:,:3])
 out=routing.local(st)
 if context is not None:
  h=context
  out.update(routing.joint(st,h['peers'],h['weights'],h['shared'][:,:3],h['standard'][:,:3],
     origin=h['origin'],group=h['group'],reps=h['reps']))
 return out
def predict(order,risk,factors,shared,standard,*,origin=None,context=None):
 """Return named ranking arrays. Default molecular factor indices are 0..n−1.

 'local' consumes no context rows. 'endorsed' and 'peers' additionally
 require context and are Joint Prediction policies. They fall back to
 the supplied input ranking when no trusted neighbour is available.
 """
 order=np.asarray(order);risk=np.asarray(risk)
 n=len(order)
 require(risk.shape==(20429,)and risk.dtype==bool and n>0,'Expected reviewed protein universe')
 routing.valid(order,20429,n,10)
 ix=np.arange(n)if origin is None else np.asarray(origin)
 require(ix.shape==(n,)and ix.dtype.kind in 'iu'and ix.min()>=0,'Invalid factor alignment')
 a,b=heads(factors,ix,order,risk)
 return reassign(order,risk,a,b,np.asarray(shared),np.asarray(standard),context=context)
