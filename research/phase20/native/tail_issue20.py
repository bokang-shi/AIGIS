"""Issue the nine independent methods. No training or downstream fitting in this process."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import json,os,sys,time,multiprocessing as mp,re,resource
import tail_live20 as live
import tail_io20 as io
from tail_score20 import demand,sha,sig,WIDTH,SIZE

PACK='fb2db6f4779291012e7f276fe20545d737fccb0287bdaadf88a2b16551241957'
INPUT='e296372a90ddca031797eb800895bd14387d4ecf704e1969ae6e0bfe6f440157'


def model(folder,pin):
    demand(re.fullmatch(r'nTailFit[A-Z]?/[0-9a-f]{16}/[0-9]+\.pbs-8',folder),'Wrong stage')
    dest=io.HOME/folder
    card=io.note(dest/'summary.json',pin)
    demand(card['inputs']==PACK and card['role_features']==sha(io.__file__)and
          not card['legacy'] and tuple(card['arms'])==live.METHODS,'Earlier training mismatch')
    directory=dest/'deployment'
    spec=io.note(directory/'manifest.json',card['package'])
    demand(spec['protocol']==sha(io.PLAN) and spec['basis']==io.PIN and
           spec['stage']==PACK and not spec['sender'],'Wrong model collection')
    return directory,card['package'],spec


def make(task):
    folder,digest,threads,k=task
    start=time.monotonic()
    path,pin,meta=model(folder,digest)
    base=path/f'group{k}'
    receipt=io.note(base/'receipt.json',meta['fitted'][str(k)]['receipt'])
    h=live.Background(path,pin,threads,role=k)
    f=io.fresh(k)
    demand(receipt['held']==sig(f.q.astype('i8')) and receipt['fold']==k and
       receipt['rows']+len(f.q)==18323 and np.all(np.diff(f.q)>0),'Evaluation scope changed')
    result=h.rank(f.axis,f.head,f.names,f.posterior)
    info=dict(omission=k,queries=len(f.q),held=receipt['held'],calibration=receipt['rows'],
              q=sig(f.q),axis=sig(f.axis),candidates=sig(result.candidates),
              order={k:sig(z)for k,z in result.orders.items()},
              seconds=time.monotonic()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
    print('Issued',k,len(f.q),round(info['seconds'],1),flush=True)
    return k,f.q,f.axis,result.candidates,result.orders,info


def launch(folder,digest):
    started=time.monotonic()
    path,pin,spec=model(folder,digest)
    dst=io.directory(io.HOME/io.token())
    count=int(os.environ['THREADS'])//4
    demand(os.environ['CUDA_VISIBLE_DEVICES']=='-1' and 3<=count<=6,'CPU only')
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        batch=list(pool.map(make,[(folder,digest,count,k)for k in range(4)]))
    axis=batch[0][2]
    q=np.concatenate([z[1]for z in batch])
    route=np.concatenate([np.full(len(z[1]),z[0],dtype='i1')for z in batch])
    couriers=np.concatenate([z[3]for z in batch])
    order=np.argsort(q)
    demand(len(np.unique(q))==len(q)==18323 and axis.shape==(SIZE,) and
           couriers.shape==(len(q),WIDTH)and np.isin(couriers,axis).all(),'Molecular scope changed')
    np.testing.assert_array_equal(np.sort(q),np.delete(np.arange(18324),15874))
    for z in batch:np.testing.assert_array_equal(z[2],axis)
    q=q[order]
    candidates=couriers[order]
    answers={method:np.concatenate([z[4][method]for z in batch])[order]for method in live.ORDERS}
    out=dst/'orders.npz'
    with out.open('xb')as fp:
        np.savez_compressed(fp,q=q,eligible=axis,fold=route[order],candidates=candidates,**answers)
    info=dict(role={z[0]:z[-1]for z in batch},axis=sig(axis),alias=1,summary_training=digest,
        weights=pin,stage=folder,molecular=io.PIN,inputs=INPUT,measurements=0,peer=False,
        known_candidates=False,legacy=False,methods=list(live.ORDERS),program=sha(__file__),
        endpoint=sha(live.__file__),packet=sha(out))
    stamp=io.save(dst/'issued.json',info)
    # Baseline is read only after the role predictions are sealed.
    old=io.HOME/io.POST
    prev=io.note(old/'summary.json',io.PIN)
    with np.load(live.base.pin(old/'orders.npz',prev['packet']),allow_pickle=False)as z:
        np.testing.assert_array_equal(z['q'],q)
        np.testing.assert_array_equal(z['fold'],route[order])
        np.testing.assert_array_equal(z['eligible'],axis)
        np.testing.assert_array_equal(z['protein'],answers['protein'])
    held=np.zeros((len(q),2637),bool)
    held[np.arange(len(q))[:,None],candidates]=True
    outside={name:int((~held[np.arange(len(q))[:,None],v]).sum())for name,v in answers.items()}
    demand(not any(z for k,z in outside.items()if k!='protein'),'Candidate leakage')
    note=dict(seal=stamp,compared=183230,proposal_misses=outside,elapsed=time.monotonic()-started,**info)
    print('Packet',sha(out),io.save(dst/'summary.json',note),flush=True)


if __name__=='__main__':
    launch(*sys.argv[1:])

