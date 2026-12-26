"""Freeze and check independent query forecasts before any panel outcome join."""
from engine import *
def rules():
 expected=('evidence.py','assay_kernel.py','measure_history.py','scale.py','increment.py','surfaces.py','engine.py','orders.py','PLAN.md','RANK_TEST.md')
 check_code()
 return dict(code={k:sha(HERE_LOCAL/k)for k in expected},recipe=sha(WORK/'joint_recipe.json'),publication=GUARD,
      surface=MARKET,unfamiliar=MIX_PINS,hpa=HPA_RELEASE,axis=AX)
def check_order(name):
 p=WORK/(name+'_orders.npz');rec=item(p.with_suffix('.json'))
 check(rec['rules']==rules()and rec['name']==name and rec['replay']['positions']==6*10*rec['lists'])
 pin(p,rec['data'])
 return rec
def freeze():
 receipts={}
 for title in DATES_LOCAL:
  check_order(title);receipts[title]=sha(WORK/(title+'_orders.json'))
 p=WORK/'forecast.json'
 note(p,dict(pinned=receipts,rules=rules(),start=sha(WORK/'choice.json')))
 log('frozen',sha(p))
def execute(name,device):
 check(name in DATES_LOCAL and device in ('cpu','cuda'))
 proposed=rules()
 note(WORK/'choice.json',proposed)
 p=WORK/(name+'_orders.npz')
 if p.with_suffix('.json').is_file():check_order(name);return
 s=surface(name);m=Model(s.c,device)
 result,replay=mapping(s,m)
 room(16*2**20)
 save(p,**result,orig=s.rows,id=s.ids,axis=AX)
 check(p.stat().st_size<16*2**20)
 note(p.with_suffix('.json'),dict(name=name,rules=proposed,engine=m.signature,source=s.proof,device=device,replay=replay,
    queries=len(s.ids),lists=len(result),data=sha(p),positions=len(s.ids)*len(result)*10))
 log('orders',name,p.stat().st_size,sha(p),'peak',status(),'device',m.gpu.peak()if m.gpu else 0)
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 else:execute(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else'cpu')

