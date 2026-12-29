"""Exchange saved attention forecasts using recorded contacts. No receiving outcomes."""
from pathlib import Path
import sys,time,os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.special import expit,log_expit
from threadpoolctl import threadpool_limits
from witness_fit22 import (BASE,FAST,MODELS,THREADS,log,note,save,load,signed,sha,HEADS,STUDY,
                           ARMS as METHODS,setup,CYCLES)
import contest_send22 as transport
from contest_send22 import (route,LAYOUTS,peer,CONTACT,anchors,FRONTIER,BALANCED,EARLIER,
    PROFILES,REFERENCE,policies,project,generate,send,tag,recover,extra)
def jobs(series,key,k,seed):
    unit=series+str(1+METHODS.index(key)).zfill(2)
    root=BASE/unit;stamp=sha(root/'verified.json')
    card=signed(root/'verified.json',stamp)
    cfg=setup(key,unit,seed,0)
    assert not card['held_labels']and card['config']==cfg
    role=root/f'role{k}'
    rec=signed(role/'verified.json',card['roles'][str(k)])
    assert rec['role']==k and rec['config']==cfg and not rec['held_labels']
    assert rec['model']==sha(MODELS/unit/f'role{k}/attention.pt')
    assert rec['rank']==sha(role/'rank.npz')
    assert len(rec['losses'])==CYCLES and np.isfinite(np.array(rec['losses'])).all()
    proof=dict(source=card['roles'][str(k)],receipt=stamp,model=rec['model'],scores=rec['scores'],
          ranks=rec['rank'],cycles=CYCLES,rows=rec['training']['count'],worker=sha(transport.__file__))
    return FAST/unit/f'role{k}',proof
def profiles(series,key,k,seed,case,axis):
    path,proof=jobs(series,key,k,seed)
    z=load(path/'scores.npz',proof['scores'])
    np.testing.assert_array_equal(z['q'],case);np.testing.assert_array_equal(z['axis'],axis)
    assert tuple(z['heads'])==HEADS
    result={name:project(v,axis,name in ('active','contest','penalty'))for name,v in generate(z['raw'])}
    assert list(result)==PROFILES
    return result,proof
def run(unit,series,seed,k):
    dest=BASE/unit/str(k);dest.mkdir(parents=True,exist_ok=True)
    t=peer.transport()
    start=time.monotonic()
    base,q,axis,fold=anchors();case=q[fold==k]
    rec=BASE/'bCurrentA'/str(k)
    ref=signed(rec/'verified.json',CONTACT[k])
    assert not ref['labels']and ref['role']==k
    proof={};cache={}
    for key in METHODS:
        cache[key],proof[key]=profiles(series,key,k,seed,case,axis)
        log('READY',key,k,round(time.monotonic()-start,1))
    for layout in LAYOUTS:
        path=dest/(layout+'.json')
        if path.exists():
            d=signed(path,sha(path))
            assert d['worker']==sha(__file__) and d['proof']==proof and d['orders']==sha(path.with_suffix('.npz'))
            continue
        z=load(rec/(layout+'.npz'),ref['held'][layout]['packet'])
        prev=recover(k,layout,case,axis)
        for field in ('q','owner','bucket'):np.testing.assert_array_equal(z[field],prev[field])
        contacts={}
        for name in ('chem','protein','reassign'):
            h=route(z,t,name);contacts[name]=(h,t.route(h,h))
        orders={tag('prior','saved',label):prev[u]for label,u in REFERENCE.items()}
        with ThreadPoolExecutor(max_workers=min(5,THREADS))as pool:
            for values in pool.map(lambda name:send(t,contacts,axis,cache[name],name),METHODS):
                orders.update(values)
        assert all(np.all(np.diff(np.sort(x,1),axis=1)>0) and x.shape==(len(case),10)for x in orders.values())
        assert len(orders)==len(REFERENCE)+sum(len(list(policies(n)))for n in METHODS)
        a=save(path.with_suffix('.npz'),q=case,axis=axis,owner=z['owner'],bucket=z['bucket'],**orders)
        pin=note(path,dict(orders=a,scope=layout,role=k,contacts=CONTACT[k],earlier=EARLIER,plan=sha(STUDY),
                           worker=sha(__file__),proof=proof,labels=False,policies=sorted(orders),
                           roster=[BALANCED,FRONTIER],job=os.environ['PBS_JOBID']))
        log('SEALED',k,layout,len(orders),pin,round(time.monotonic()-start,1))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])-1)
