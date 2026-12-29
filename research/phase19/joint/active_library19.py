"""Joint Prediction for an approved StudyCandidate and ActiveMode. No fitting.

The previous scheduled 24-activation test exercises this same route using
the original stored chemistry, review and pairwise inputs. A genuine raw
query must instead go through Fresh, which regenerates every input.
"""
from types import SimpleNamespace as NS
import copy
import numpy as np
from signed_service19 import verify
from library_profile19 import KEYS
from library_router19 import merge
from library_policies19 import Forest
from pair_portable19 import supplied

MOLECULE='9f89a341a5e7b9f67cfd38c02d42f56d9a54f992603e71f4ba4dded3a22b5116'
PROJECT='e9ed9c320cd21f457291e47365e4057b938479549a01bad8e7861147a262c61b'
CHOICES=('paired__standard','paired__probit','paired__signed_veto','trade__standard','trade__signed_veto')
def load(root,models,threads):
    from active_mode19 import ActiveMode
    mode=ActiveMode(root,MOLECULE,device='cpu')
    forest=Forest(models,PROJECT,threads=threads)
    np.testing.assert_array_equal(forest.app.ok,mode.model.codes[:-1]>=0)
    return mode,forest
class _Tap:
    """Forward the exact molecular calibration call and retain all head logits."""
    def __init__(self,calibration):
        self.calibration=calibration;self.values=None
    def score(self,slate,*,threads):
        if self.values is not None:raise RuntimeError('single molecular pass required')
        self.values=self.calibration.score(slate,threads=threads)
        return self.values
def wrap(stage,calibration,mode,fold,threads):
    from cx_live19 import _Step
    verify(fold is None or fold==stage.model.fold==stage.previous.stage.fold,'fold mismatch')
    verify(mode.model.cohort=='late','wrong clock')
    np.testing.assert_array_equal(stage.eligible,mode.model.codes[:-1]>=0)
    view=_Tap(calibration)
    return _Step(stage,view,mode,fold,threads,None),view
def packet(z,calibration,packed):
    known=z.clear
    x=calibration.values
    assert known.shape==(len(packed),)and known.dtype==bool
    assert set(KEYS)<=set(x)
    np.testing.assert_array_equal(x['active'],z.state.active)
    np.testing.assert_array_equal(x['weak'],z.state.weak)
    np.testing.assert_array_equal(z.orders['prior'][~known],z.orders['molecule'][~known])
    return NS(fp=packed,primary=z.orders['molecule'],native=z.original_slots,
           blocked=~known,raw={k:x[k]for k in KEYS})
def rank(forest,strings,x):
    return supplied(forest,strings,x,('trade','paired'))
class Fresh:
    """Supply the immutable, initialized raw StudyCandidate, not a prediction table."""
    def __init__(self,study,mode,forest,*,threads=2):
        self.base=study.candidate
        self.model=mode
        self.bank=forest
        self.threads=int(threads)
        verify(1<=self.threads<=128,'thread count')
        np.testing.assert_array_equal(self.base.engine.eligible,forest.app.ok)
    def _one(self,strings,fold=None):
        inner=copy.copy(self.base)
        source=inner.predictor._refinement.primary.calibrator
        inner.engine,view=wrap(inner.engine,source,self.model,fold,self.threads)
        z=inner.predict(strings,include_control=True)
        return packet(z,view,z.packed),z
    def predict(self,strings,*,batch=24):
        if not isinstance(strings,list)or not strings or not all(isinstance(s,str)and s.strip()for s in strings):
            raise ValueError('one supplied, nonempty string list required')
        if not 1<=batch<=160:raise ValueError('invalid batch')
        # Batch molecular inference only. Execute one graph for the actual library.
        x=merge([self._one(strings[i:i+batch])[0]for i in range(0,len(strings),batch)])
        return NS(independent=x.primary,blocked=x.blocked,alternatives=rank(self.bank,strings,x))
def probe(forest,strings,x,reference):
    def replay(idx):
        y=NS(**{key:getattr(x,key)[idx]for key in ('fp','native','primary','blocked')},
             raw={k:v[idx]for k,v in x.raw.items()})
        return rank(forest,[strings[j]for j in idx],y)
    n=len(strings)
    counts={}
    for key,idx in [('reverse',np.arange(n)[::-1]),('repeat',np.r_[np.arange(n)[::-1],0,0,3])]:
        y=replay(idx);counts[key]=0
        for k,x0 in y.items():
            np.testing.assert_array_equal(x0,reference[k][idx]);counts[key]+=x0.size
    for key,idx in [('one',np.array([4])),('aliases',np.array([3,3,3]))]:
        y=replay(idx);counts[key]=0
        for v in y.values():
            np.testing.assert_array_equal(v,x.primary[idx]);counts[key]+=v.size
    return counts
