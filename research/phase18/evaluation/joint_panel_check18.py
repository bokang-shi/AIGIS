"""Reproduce the existing leaderboard with the compact packet, before new outcomes."""
from joint_panel_audit18 import *
from test_joint_panel18 import example
def check(mode):
 index,known,p,s,proof,orders=frame(mode,True)
 meta,y=labels(True)
 data=folder(True)/'report'
 t=data/'summary.tsv'
 assert sha(t)==jsonread(data/'summary.json')['files']['summary.tsv']
 with t.open(encoding='utf8')as g:rows=list(csv.DictReader(g,delimiter='\t'))
 checks=0
 for panel in DEV:
  scope='new_scaffold'if mode=='forward'else'identity'
  d=pack_panel(panel,scope,meta,y,index)
  for k,v in orders.items():
   actual=accuracy(d,v).measures
   ref=[r for r in rows if r['method']==k and r['panel']==panel and r['scope']==scope and r['library']==mode]
   if not ref:continue
   assert len(ref)==1
   for key in ('A','W','first','recall','map10','targets'):
    assert np.isclose(actual[key],float(ref[0][key]),atol=1.e-10,rtol=0.),(panel,scope,k,key,actual[key],ref[0][key])
    checks+=1
   if k in ('sure_dual_agree','early_dual'):print(mode,panel,k,actual['map10'],actual['study'],flush=True)
  supplied={**orders,**{k:orders['early_dual']for k in ALTERNATIVES}}
  summary,comparisons,detail=measured(d,supplied,tuple(supplied),mode)
  assert len(summary)==len(supplied)and len(detail)>0
  assert all(abs(x['delta'])<1.e-9 for x in comparisons if x['reference']=='early_dual')
 print('verified',mode,checks,flush=True)
if __name__=='__main__':
 for mode in ('mixed','forward','disjoint'):check(mode)
