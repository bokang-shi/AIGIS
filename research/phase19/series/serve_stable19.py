"""Use a constant, single-molecule geometry for operations that quantise predictions.

The molecular net on a seven-item CPU batch straddled one half-precision
rounding boundary on reversal. Full study search matched identically. Keep
the two upstream neural geometries fixed on every entry point. No class,
weight or file from the original predictor is changed.
"""
from study_service19 import SyntheticStudy,np,require
from solo_ten19 import SoloTen
def per_row(op,bits,targets):
 require(len(bits)>0 and len(bits)==len(targets),'Nonempty aligned batch expected')
 return np.concatenate([op(np.ascontiguousarray(bits[j:j+1]),np.ascontiguousarray(targets[j:j+1]))
                        for j in range(len(bits))])
class _Rows:
 def __init__(self,source):self.source=source
 def __getattr__(self,name):return getattr(self.source,name)
 def molecular(self,packed,native):
  return per_row(self.source.molecular,packed,native)
 def rank(self,*args,**kwargs):
  return SoloTen.rank(self,*args,**kwargs)
class IndependentStudy(SyntheticStudy):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.model=_Rows(self.model)
 def activations(self,packed,native):
  return per_row(super().activations,packed,native)
