"""Choose the ten highest expected AP positions under complementary panels.

The two sequences must be disjoint. Rewards change with the selected rank
but not with previous assignments to the other sequence. For a calibrated
model the solution is exact under the development case-control estimand.
"""
import numpy as np
import itertools
def solve(value,weak=None,cost=0.):
 # State (i,j) means i known and j unfamiliar identities have been used.
 assert value.ndim==3 and value.shape[1]==2 and value.shape[2]>=10
 n=len(value)
 if weak is None:weak=np.zeros_like(value)
 assert np.isfinite(value).all()and np.isfinite(weak).all()
 history={};dp=[0.]*11
 for k in range(9,-1,-1):
  nxt=[]
  for i in range(k+1):
   j=k-i
   u=value[:,0,i]/(k+1)-cost*weak[:,0,i]+dp[i+1]
   v=value[:,1,j]/(k+1)-cost*weak[:,1,j]+dp[i]
   history[i,j]=v>u
   nxt.append(np.maximum(u,v))
  dp=nxt
 ix=np.arange(n);known=np.zeros(n,'i4');transfer=known.copy()
 pick=[]
 for k in range(10):
  choices=np.stack([history[i,k-i]for i in range(k+1)],1)
  new=choices[ix,known]
  pick.append(new);known+=~new;transfer+=new
 return np.column_stack(pick),dp[0]
def assemble(queue,positions):
 q=np.arange(len(positions))[:,None]
 j=np.where(positions,positions.cumsum(1),(~positions).cumsum(1))-1
 return queue[q,positions.astype('i4'),j]
def verify():
 rng=np.random.default_rng(251226)
 a=rng.random((13,2,10));w=rng.random(a.shape);cost=.064
 a[0]=0.;w[0]=0.
 mask,score=solve(a,w,cost)
 def actual(m):return (assemble(a,m)/np.arange(1,11)-cost*assemble(w,m)).sum(1)
 brute=np.stack([actual(np.broadcast_to(row,(13,10)))for row in itertools.product((False,True),repeat=10)])
 np.testing.assert_allclose(score,brute.max(0),atol=1.e-10)
 np.testing.assert_allclose(actual(mask),score,atol=1.e-10)
 assert not mask[0].any()
 j=np.array([6,1,1,8,10]);np.testing.assert_array_equal(solve(a[j],w[j],cost)[0],mask[j])
 # Test the profile against exact AP on hand-generated outcomes.
 y=rng.integers(2,size=(34,2,10))
 y[np.arange(34),rng.integers(2,size=34)]=0
 m=rng.random((34,10))<.41
 found=assemble(y,m)
 expected=assemble(y*y.cumsum(2),m)
 np.testing.assert_array_equal(expected,found*found.cumsum(1))
 print('Verified DP against 1024 exact alternatives, including a full tie and weak charges')
def sigmoid(x):return np.exp(-np.logaddexp(0.,-x))
def fixed(x):
 # Parametric displacement schedule, never fitted with unfamiliar labels.
 t=np.arange(1,11,dtype='f')[None]
 return x[:,None]*t**-1.48
def responsibility(u,fields):
 def get(k):return u[:,fields.index(k)]
 evidence=get('agreement.scores')
 confidence=get('agreement.cover')
 transition=get('propensity.blend')
 empirical=.59*confidence+.41*transition+.65*evidence
 return empirical
def utility(u,names,forecasts,query,mode,design,penalty,offset):
 # No operation aggregates over inference rows.
 known_only=mode=='known'
 forecasts=forecasts[:,:,:10]
 credit,act,weak,report=forecasts.transpose(3,0,1,2)
 activity=credit*.73+.27*act
 value=activity.copy();bad=weak.copy()
 e=responsibility(u,names)
 risk=query[:,0]
 if mode in ('known','conditional'):risk=np.zeros_like(e)
 if known_only:
  value[:,1]=fixed(np.full(len(e),.48,'f'))
  bad[:,1]=fixed(np.full(len(e),.12,'f'))
 # Different hypotheses differ in how much an adapted conditional score
 # should override the prior versus only paying for the supported slot.
 if design=='confidence':price=.60*e
 elif design=='free':price=np.zeros_like(e)
 elif design=='route':price=.64*(risk+1.)
 elif design=='blend':price=.42*e+.28*(risk+1.)
 elif design=='restore':
  price=.57*e
  value[:,1]=fixed(np.full(len(e),.48,'f'))
  bad[:,1]=fixed(np.full(len(e),.12,'f'))
 elif design=='sign':
  price=.37*e+.25*(risk+1.)
  value=act.copy()
  assert not known_only
 elif design=='reported':
  price=.44*e
  value=report.copy();assert not known_only
 else:raise KeyError(design)
 # Relative price reflects a user-chosen balance between the two panels.
 factor=np.exp(np.clip(price+offset,-5.,3.))
 value[:,1]*=factor[:,None];bad[:,1]*=factor[:,None]
 return solve(value,bad,penalty)[0]
if __name__=='__main__':verify()

