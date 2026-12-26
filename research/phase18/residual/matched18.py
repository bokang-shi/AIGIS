"""Calibrate sign-response controls and issue full ranking and membership tests."""
from paths18 import *
import sign18 as policy
import admit18 as model
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'renewal'))
import roster18 as ro
PINS=sha(H/'PAIRING.md')
B0=R/'residual'
NAMES=('early','full','exposure','frequency','exchange','recent','exchange1','expected')
def inputs():
 first=verified('residual_first');assert first['feature']==sha(Path(policy.__file__))
 p=read(B0/'probability.npz')
 row=p.pop('row')
 result={}
 for k in policy.VARIANTS:result[k]={h:p[k+'__'+h]for h in policy.HEADS}
 for key in ('expected','exchange1','exchange2','exchange3','exchange4'):
  t=verified('residual_pair_'+key)
  assert t['plan']==PINS
  q=read(B0/(key+'.npz'));assert np.array_equal(q.pop('row'),row)
  result[key]=q
 base=read(B0/'first.npz','row','reference','veto');assert np.array_equal(base.pop('row'),row)
 v=read(ro.ROOT/'neighbour.npz','real_id')['real_id'][-len(row):]
 known=read(ro.ROOT/'update.npz','known')['known']
 return row,dict(current=base['reference'],veto=base['veto'],known=known,t=v,record=p['record']),result
def orders():
 row,state,data=inputs()
 out=dict(row=row,reference=state['current']);lookup={}
 for k in NAMES:
  r=model.choices(**state,**data[k])
  check=np.array([100,9,99,100,len(row)-1,0])
  q=model.choices(**{j:v[check]if j!='known'else v for j,v in state.items()},**{j:v[check]for j,v in data[k].items()})
  for key,v in r.items():
   assert np.array_equal(v[check],q[key])
   out[k+'__'+key]=v
  if k in ('early','expected','exchange1','full'):
   extra=policy.issue(state['current'],state['known'],state['t'],state['veto'],state['record'],**data[k])
   for a,b in extra.items():
    if k in ('early','full'):
     prev=read(B0/'first.npz',k+'__'+a)[k+'__'+a]
     assert np.array_equal(b,prev),a
    out[k+'__first_'+a]=b
  stamp(k,len(out))
 f=B0/'expanded.npz';ro.compressed(f,**out)
 parents=['residual_first','residual_repetitions']+['residual_pair_'+k for k in ('expected','exchange1','exchange2','exchange3','exchange4')]
 done('residual_decisions',[f],pins={k:sha(J/(k+'.json'))for k in parents},plan=PINS,
     code=sha(Path(__file__)),decision=sha(Path(model.__file__)),procedures=len(out)-2)
if __name__=='__main__':
 with threadpool_limits(1):orders()
