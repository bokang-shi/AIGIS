"""Freeze matched count interventions on already registered peer rankings.

The designated K here counts chemical exemplars, not the ten target slots.
The query set, trust function, candidate inputs and anchor all remain fixed.
"""
from joint_broad_forecast18 import *
COUNTS=(0,1,2,4,8,12)
COUNT_DIR=DEST/'capacity'
MODES_TEST=('mixed','forward')
PAIRS=(('sure_dual_agree','broad_sure','dual_agree'),('early_dual','aligned_minimal_first','dual'))
def run():
 contract=freeze()
 a=remote(materials())
 COUNT_DIR.mkdir(exist_ok=True,parents=True)
 first=time.monotonic()
 for kind in MODES_TEST:
  original,w=libraries(a,kind)
  verify(kind,contract)
  for limit in COUNTS:
   stem=COUNT_DIR/(kind+'_'+str(limit));p=stem.with_suffix('.json');f=stem.with_suffix('.npz')
   if p.exists():
    note=load(p);assert note['contract']==contract and note['data']==sha(f)and note['script']==sha(Path(__file__))
    continue
   ids=original.copy();sim=w.copy()
   ids[:,limit:]=-1;sim[:,limit:]=0.
   active=np.flatnonzero((sim>CHEM).any(1))
   result={key:a.fields[baseline].astype('i2')for key,baseline,_ in PAIRS}
   for i in range(0,len(active),256):
    q=active[i:i+256]
    fields=compress(a.query[q],a.query,ids[q],sim[q])
    for key,base,mode in PAIRS:
     result[key][q]=score(fields,a.known,base,(mode,),a.prior)[0][mode]
   if limit==12:
    with np.load(ROOT_OUT/(kind+'.npz'))as z:
     for key,v in result.items():np.testing.assert_array_equal(z[key],v)
   save(f,**result)
   dump(p,dict(mode=kind,k=limit,contract=contract,active=len(active),data=sha(f),script=sha(Path(__file__))))
   print(kind,limit,len(active),round(time.monotonic()-first,1),flush=True)
if __name__=='__main__':run()
