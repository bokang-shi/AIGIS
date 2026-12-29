"""Open the comparison addresses only after sealing all 16 full-axis cubes."""
import json,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from slice22 import sha,CELLS,HERE
import analogue_issue22 as issue
from analogue_issue22 import METHODS,ENDPOINTS,VIEWS,Q,T,OUT,SCR,PLAN,THREADS,note
SOURCE='e3efa8020bd3ad95b0b67f8e6f02b30fe7375399f72d132cc6e9f9fbb3cf8775'
def read(job):
    src,method,endpoint=job
    path=OUT/src/method/'verified.json'
    js=json.loads(path.read_bytes())
    c=js['config']
    assert c['code']==sha(Path(issue.__file__))==SOURCE
    assert c['chemistry']==method and not c['labels'] and c['plan']==sha(PLAN)
    assert c['input']==sha(OUT/'frExactBank'/'verified.json')
    assert c['receptors']==list(VIEWS) and c['endpoints']==list(ENDPOINTS)
    name=endpoint+'.npy';p=SCR/src/method/name
    assert js['files'][name]==sha(p)
    a=np.load(p,mmap_mode='r',allow_pickle=False)
    assert a.shape==(Q,T,len(VIEWS)) and np.isfinite(a).all()
    return method,endpoint,a,dict(input=sha(path),array=js['files'][name],job=js['job'],release=js['release'])
def run(src,unit):
    tasks=[(src,a,b)for a in METHODS for b in ENDPOINTS]
    with ThreadPoolExecutor(max_workers=min(THREADS,len(tasks)))as workers:
        verified=list(workers.map(read,tasks))
        models={m+e:meta for m,e,x,meta in verified}
        assert len(models)==16
        assert sha(HERE/'grade_cells.npz')==CELLS
        with np.load(HERE/'grade_cells.npz')as f:i,j=f['i'],f['j']
        assert len(i)==len(j)==9837
        def extract(item):
            m,e,a,_=item
            values={}
            for r,what in enumerate(VIEWS):
                key='exactD'+m+what.title()+e
                z=a[:,:,r].astype(np.float64)
                v=z[i,j]
                values[key]=v
                values[key+'__global']=(v-z.mean())/max(z.std(),1.e-7)
                values[key+'__std']=(v-z.mean(1)[i])/z.std(1)[i].clip(1.e-7)
            return values
        measurements={k:v for block in workers.map(extract,verified)for k,v in block.items()}
    assert len(measurements)==480 and all(np.isfinite(v).all() for v in measurements.values())
    path=OUT/unit;path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'issued.npz',**measurements)
    key=note(path/'issued.json',dict(analogues=True,models=models,index=CELLS,source=sha(Path(__file__)),
             tag=src,count=160,sha=sha(path/'issued.npz'),job=os.environ['PBS_JOBID']))
    print('ISSUED',key,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run(*sys.argv[1:])
