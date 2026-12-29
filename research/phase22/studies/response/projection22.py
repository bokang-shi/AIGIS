"""Extract six ensemble means from complete predictions for treatment of dose profiles."""
from pathlib import Path
import os,json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from scale22 import component,SEED
from slice22 import ROOT,HERE,sha

# No experimental outcome, receiver membership list or comparison axis is read here.
KEEP={
 'ordinalN':[(1,1),(2,0)],'ordinal':[(1,1)],'ordinalR':[(1,1)],
 'inverse':[(0,1)],'turnover':[(1,1)],'turnoverN':[(2,0)],
}
def run():
    d=ROOT/'results/response'/os.environ['UNIT']
    d.mkdir(exist_ok=True,parents=True)
    assert sha(HERE/'strong22.py')=='89b74ab1d8d2c2e9cd646d86d14ab75a2acf82abfecdf53c83978c57dc335db9'
    result={};proof={}
    with ThreadPoolExecutor(max_workers=6)as pool:
        for arm,(v,receipt)in zip(KEEP,pool.map(component,KEEP)):
            proof.update(receipt)
            for a,b in KEEP[arm]:
                name=arm+'_'+['Ki','Kd','IC50'][a]+['_Margin','_Mean'][b]
                z=np.ascontiguousarray(v[:,:,a,b],dtype='<f8')
                assert z.shape==(573,2607)and np.isfinite(z).all()
                result[name]=z
    dest=d/'projected.npz'
    np.savez_compressed(dest,**result)
    card=dict(release=sha(Path(__file__)),predictions=sha(dest),keys=sorted(result),
              proof=proof,seeds=SEED,mask=False,outcomes=False,job=os.environ['PBS_JOBID'])
    (d/'projected.json').write_text(json.dumps(card,sort_keys=True,indent=1)+'\n')
    print('SIGNED',sha(d/'projected.json'),dest.stat().st_size,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
