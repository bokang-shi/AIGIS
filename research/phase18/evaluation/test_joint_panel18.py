"""Role protection, aliasing, shuffle and singleton tests with fictitious IDs."""
from joint_panel_policy18 import *
from joint_panel_response18 import RECIPES
from joint_novel_api18 import METHODS
import unittest
def example(n=731):
 rng=np.random.default_rng(81851)
 known=np.arange(20429)<1593
 def choices(pool,k):
  return np.stack([rng.choice(pool,k,replace=False)for i in range(n)])
 sure=choices(np.arange(1603),10);early=choices(np.arange(1650),10)
 sure[::3]=choices(np.arange(1593,1610),10)[::3]
 early[::4]=choices(np.r_[0:14,1593:1603],10)[::4]
 direct={k:choices(np.arange(15),12)for k in RECIPES}
 extra={k:choices(np.arange(1593,1610),12)for k in METHODS}
 for k in ('transport','counter','distinct'):extra[k+'_gate']=rng.normal(size=(n,4))
 for k in ('joint','self','measured'):direct[k+'_gate']=rng.normal(size=(n,5))
 idx=choices(np.arange(n),12);sim=rng.uniform(.30,.96,size=(n,12)).astype('f')
 sim[::17]=0.
 return sure,early,known,direct,extra,idx,sim
class TestLibraryAllocation(unittest.TestCase):
 def test_batch(self):
  a,b,k,d,h,p,z=example()
  base=allocate(a,b,k,d,h,p,z,batch=179)
  ix=np.array([0,15,44,26,26,len(a)-1,12])
  for batch in (1,4):
   second=allocate(a[ix],b[ix],k,{x:v[ix]for x,v in d.items()},{x:v[ix]for x,v in h.items()},p[ix],z[ix],batch=batch)
   for name in ALTERNATIVES:np.testing.assert_array_equal(second[name],base[name][ix])
  for name,l in base.items():
   control=b if name in ('novel_only','priority','expand','wide_review')else a
   np.testing.assert_array_equal(l[::17],control[::17])
   self.assertTrue((np.diff(np.sort(l,axis=1),axis=1)>0).all())
   if name in ('joint_direct','mixed_direct','head_safe','admit'):np.testing.assert_array_equal(k[l],k[a])
   if name=='head_safe':np.testing.assert_array_equal(np.sort(l,axis=1),np.sort(a,axis=1))
   if name in ('mixed_direct','joint_direct'):np.testing.assert_array_equal(l[~k[a]],a[~k[a]])
 def test_exchanges(self):
  a,b,k,d,h,p,z=example(48)
  proposal=h['transport']
  for depth in (0,1,2):
   for pos in (0,2,9):
    moved=exchange(b,k,proposal,np.full(len(a),depth),location=pos,head=2)
    self.assertTrue((np.diff(np.sort(moved,axis=1))>0).all())
    np.testing.assert_array_equal(moved[:,:2],b[:,:2])
    removed=~(b[:,:,None]==moved[:,None,:]).any(2)
    self.assertTrue((removed.sum(1)<=depth).all())
    self.assertFalse(((k[b]&(k[b].cumsum(1)==1))&removed).any())
    self.assertFalse((((~k[b])&((~k[b]).cumsum(1)==1))&removed).any())
if __name__=='__main__':unittest.main()
