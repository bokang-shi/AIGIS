"""Counterfactual row-isolation checks on historical offers, no outcomes."""
from series_dense_io18 import *
from joint_panel_fit18 import library
import first_ballot18 as row
import joint_novel_evidence18 as features
from joint_novel_api18 import arrange
from joint_full_policy18 import prior
RELEASE='514e2d250c12f7837ac2ae56de222ee4e7197926850831ea526d97b35b8652b6'
HEADER='423d16f0e0ed7427803916ed383ed6e0abeb84945d05cc2c79db96674d1772c8'
def run(write_result):
 library()
 pkg=load(pin(HERE/'series_release18.json',RELEASE))
 for name in ('joint_novel_evidence18.py','joint_novel_api18.py','first_ballot18.py','joint_full_policy18.py'):
  pin(HERE/name,pkg['files']['evaluation/'+name])
 a,_,_,_=locations(True)
 root=a/'evaluation/broad_joint';folder=root/'first_study'
 h=load(pin(folder/'local.json',HEADER))
 values=read(pin(folder/'local.npz',h['header']))
 for k,v in values.items():assert stamp(v)==h['fields'][k]
 target=read(pin(root/'registration.npz',h['registration']),'origin','sources')
 for k,v in target.items():np.testing.assert_array_equal(v,values[k])
 assert np.array_equal(values['index'],np.arange(47751))
 m=row.independent(folder,threads=2)
 rnd=np.random.default_rng(177811)
 test=[];total=[];overlap={}
 for j,label in enumerate(('offaxis','supported_late')):
  ix=np.flatnonzero(values['sources']==j)
  assert len(ix)==(2651,45100)[j]
  selected=ix[np.r_[0,len(ix)-1,rnd.choice(np.arange(1,len(ix)-1),251,replace=False)]]
  origin=values['origin'][selected]
  source=a/'publication/results/horizon'/('aggregate_'+label+'.npz')
  card=h['input_confirmed'][label]
  with np.load(pin(source,card['horizon']),allow_pickle=False)as x:
   np.testing.assert_array_equal(x['origin'][origin],origin)
   data=np.stack([x[k][origin]for k in row.CHANNEL],axis=1)
  test.append(data);total.append(selected)
  overlap[label]=dict(rows=len(ix),all_slots=int(values['original'][ix].size),
      distinct_heads=int((values['original'][ix,0]!=values['solo'][ix,0]).sum()),
      positions_changed_from_old_joint=int(card['positions_change']))
 test=np.concatenate(test);total=np.concatenate(total)
 original=prior(test,m)
 for k,origin in [('ballot','original'),('solo','solo')]:
  np.testing.assert_array_equal(original[k],values[origin][total])
 order=np.r_[244,0,1,244,505,rnd.permutation(len(test))]
 for width in (1,47):
  ballot,_=row.views(test[order],batch=width)
  solo,margin=m.solo(test[order],batch=width)
  for k,out in [('ballot',ballot),('solo',solo),('margin',margin)]:
   np.testing.assert_array_equal(out,original[k][order])
 # A dummy reference is indexed by the zero-weight branch. Replace it
 # with a wholly different ranking. Neither shortlist nor features may move.
 fixed=tuple(np.zeros((6,20429),'f')for _ in range(4))
 for lo in range(0,len(test),48):
  a=test[lo:lo+48];n=len(a)
  empty=np.full((n,12),-1,'i4')
  dummy=np.asarray([rnd.choice(20429,184,replace=False)for _ in range(6)])[None]
  def check(ref):return features.surface(a,ref,empty,np.zeros_like(empty,dtype='f'),fixed)
  z,k,x,_=check(a[:1]);other,keys,y,_=check(dummy)
  assert k==keys
  np.testing.assert_array_equal(other,z);np.testing.assert_array_equal(y,x)
  solo,_=arrange(z,m.qualities(k,x,('independent',))['independent'])
  np.testing.assert_array_equal(solo,original['solo'][lo:lo+48])
 out=dict(script=sha(Path(__file__)),source=HEADER,package=RELEASE,registered=len(values['index']),panels=overlap,
  checked_queries=len(test),positions=len(test)*24,positions_with_duplicates=len(order)*24,
  checked_replayed_widths=[1,47],dummy_replaced_features=len(test)*x.shape[1]*x.shape[2],
  rows=stamp(total),fields={k:stamp(original[k])for k in ('ballot','solo','margin')},mismatches=0)
 print(out)
 p=HERE/'first_ballot_independence.json'
 if write_result and not p.exists():text(p,out)
 if p.exists():assert load(p)==out
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 a=argparse.ArgumentParser();a.add_argument('--write',action='store_true')
 run(a.parse_args().write)
