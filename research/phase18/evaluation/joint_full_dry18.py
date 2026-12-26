"""Independent CPU parity on caller-provided direct heads and first-study views."""
from joint_panel_record18 import *
from joint_panel_fit18 import library
from joint_full18 import Complete
from joint_panel_response18 import Response
from joint_broad_service18 import FIELDS,predict_records
from first_ballot18 import independent
import joint_full_policy18 as policy
from types import SimpleNamespace
ROOT=D/'integrated'
RECIPE='6ca6784ceeb1f6564d8905160348c66da4a34519d2a5963dffec2d2ec53e1e2c'
class Base:
 def __init__(self,acc,known):
  self.acc=acc;self.known=known
 def predict_prepared(self,batch,*,reference,baseline,strategy):
  return predict_records(batch['entries'][0],self.acc,self.known,*batch['entries'][1:],baseline=baseline,
      strategy=strategy,context=None if reference is None else reference['entries'])
def create():
 assert sha(ROOT/'test.json')==RECIPE
 note=jsonread(ROOT/'test.json')
 assert sha(ROOT/'fixture.npz')==note['fixture']and sha(ROOT/'input.tsv')==note['input']
 assert sha(HERE/'joint_full_fixture18.py')==note['code']
 data=read(ROOT/'fixture.npz')
 library()
 inst=Complete.__new__(Complete);inst.version='exercise'
 inst.acc=data['acc'];inst.known=data['known'];inst.rules=policy
 spec=jsonread(HERE/'joint_supported_models.json')
 fit=Response(L/'fit',spec['heads'],2)
 inst.direct=SimpleNamespace(inverse={k:j for j,k in enumerate(inst.acc)},fit=fit,library=Base(inst.acc,inst.known))
 inst.discovery=independent(D/'first_study',threads=2)
 return inst,data
def prepare(s,x,index):
 n=len(index)
 source=[];keys=x['keys'][index]
 for i,j in enumerate(index):
  opts=x['positions'][j];m={k:s.acc[v].tolist()for k,v in zip(FIELDS,opts,strict=True)}
  source.append(dict(query_id='pair-'+str(i),structural_screen=dict(eligible=True,temporal_eligible=True),allocation=dict(alternatives=m)))
 data=dict(position=list(range(n)),query_id=[r['query_id']for r in source],
    entries=(source,x['fp'][index],keys[:,0],keys[:,1]),positions=x['positions'][index],
    offer=ep.prepare(x['ids'][index],x['features'][index]),review_contract=s.version)
 data.update(policy.prior(x['views'][index],s.discovery))
 return data
def forecasts(s,b,*,reference=None):
 pred=s.analyze(b,reference=reference)
 anchor,ranks,trace,query=pred
 orders={}
 for k in policy.MODES:
  result=s.deliver(pred,strategy=k)
  z=np.asarray([[s.direct.inverse[v]for v in row['order']]for row in result],'i2')
  np.testing.assert_array_equal(z,ranks[k])
  orders[k]=z
 return orders,trace
def replay(s,x,verbose=True):
 ix=np.arange(len(x['index']))
 b=prepare(s,x,ix)
 np.testing.assert_array_equal(b['ballot'],x['ballot'])
 np.testing.assert_array_equal(b['solo'],x['solo'])
 ref,trace=forecasts(s,b)
 focus=x['focus']
 eligible=(x['peer']>=0)&(x['weight']>.33)
 def sites(p):return np.where(p>=0,x['index'][p],-1)
 np.testing.assert_array_equal(sites(trace['peers'][focus]),np.where(eligible,x['peer'],-1))
 np.testing.assert_allclose(trace['weights'][focus],np.where(eligible,x['weight'],0.),atol=1.e-6)
 for key in ('correct','resolve','broad','proof','locked','low_confidence'):
  np.testing.assert_array_equal(ref[key][focus],x[key])
 # Alias duplication, reverse ordering, past-library isolation.
 for selected in (ix[::-1],ix[:-3],ix[[0,0]]):
  z=prepare(s,x,selected)
  current,info=forecasts(s,z)
  for key in policy.MODES:
   expected=ref[key][selected]if len(selected)>2 else z['positions'][:,1 if key in policy.EARLY else 0]
   np.testing.assert_array_equal(expected,current[key])
 prior=prepare(s,x,ix[1:46]);test=prepare(s,x,ix[[0,46,61]])
 fixed,_=forecasts(s,test,reference=prior)
 for i,j in enumerate([0,46,61]):
  alone,_=forecasts(s,prepare(s,x,ix[[j]]),reference=prior)
  for k,v in alone.items():np.testing.assert_array_equal(v[0],fixed[k][i])
 if verbose:print('passed',len(focus),len(ix),len(ref),'trusted',int(trace['trust'].sum()),flush=True)
 return ref,trace
if __name__=='__main__':replay(*create())
