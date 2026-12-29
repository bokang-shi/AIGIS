"""Recompute just the study-free, graph-free direct molecular outputs.

The input is a signed list of approved strings and omitted roles. File
and npz-member access is bounded during inference. No outcome lookup.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import os,resource,multiprocessing as mp,sys,time
import numpy as np
from threadpoolctl import threadpool_limits
import local_only20 as local
import tail_io20 as io
from tail_score20 import demand,sha,sig,HEAD

WORDS='4e29b73fd407dc4513e0bc98af6770b911fcd0a66b077441dbb6e924fc2b86b6'
INPUT='e296372a90ddca031797eb800895bd14387d4ecf704e1969ae6e0bfe6f440157'
HOME=io.ROOT/'inputs/native/clean_words_A'


@contextmanager
def enforce():
    files=set()
    keys=set()
    guard=[True]
    def check(event,args):
        if guard[0] and event=='open' and isinstance(args[0],str):
            p=Path(args[0])
            if p.suffix in ('.npy','.npz'):
                demand(p.name in ['measured.npy','broad.npy','library.npz'],'Unexpected archive')
                files.add(p.name)
            if p.suffix=='.txt' and p.parent.name.startswith('fold') and p.name!='direct.txt':
                raise ValueError('Extraneous estimator')
    with np.load(HOME/'original.npz',allow_pickle=False)as file:
        dtype=type(file)
    original=dtype.__getitem__
    def limited(self,key):
        demand(key in local.FIELDS,'Unexpected chemistry record')
        keys.add(key)
        return original(self,key)
    dtype.__getitem__=limited
    sys.addaudithook(check)
    try:yield files,keys
    finally:
        guard[0]=False
        dtype.__getitem__=original


def trial(args):
    k,probe,threads=args
    start=time.monotonic()
    receipt=io.note(HOME/'issued.json',WORDS)
    source=HOME/'original.npz'
    demand(not receipt['labels']and not receipt['order_or_logits']and
           sha(source)==receipt['packet']==INPUT,'Incorrect inputs')
    with np.load(source,allow_pickle=False)as f:
        q,fold,words,clear=(f[key]for key in ('q','fold','smiles','clear'))
    np.testing.assert_array_equal(q,np.delete(np.arange(18324),15874))
    address=np.flatnonzero(fold==k)
    choose=np.linspace(0,len(address)-1,16,dtype=int)if probe else np.arange(len(address))
    ix=address[choose]
    demand(clear[ix].all(),'Missing approval')
    with enforce()as (files,keys),threadpool_limits(1,user_api='blas'),threadpool_limits(threads,user_api='openmp'):
        scorer=local.Direct(threads)
        estimated=scorer.predict(words[ix].tolist(),clear[ix],role=k,batch=24)
        demand(set(keys)==set(local.FIELDS) and files=={'library.npz','measured.npy','broad.npy'},
               'Inconsistent chemistry bank')
    demand(estimated.use.all()and set(estimated.head)==set(HEAD)
      and estimated.names==('direct',)and estimated.posterior.shape==(len(ix),2117,1),
      'Inconsistent coverage')
    data=dict(script=sha(__file__),implementation=sha(local.__file__),role=k,queries=len(ix),
       source=WORDS,probe=probe,axis=sig(estimated.axis),receiver=sig(q[ix]),fp=sig(estimated.fp),
       identity=[sig(estimated.raw),sig(estimated.neutral)],carrier={a:sig(v)for a,v in estimated.head.items()},
       direct=sig(estimated.posterior[:,:,0]),keys=sorted(keys),archives=sorted(files),
       models=local.base.MODEL,history=local.base.RELEASE,elapsed=time.monotonic()-start)
    # Only now compare with the separately frozen original fields.
    target=io.HOME/io.token()
    pin=io.save(target/f'role{k}.json',data)
    print('Isolated direct emission',k,pin,round(data['elapsed'],2),flush=True)
    ref=io.fresh(k)
    np.testing.assert_array_equal(ref.q[choose],q[ix])
    np.testing.assert_array_equal(ref.axis,estimated.axis)
    np.testing.assert_array_equal(ref.posterior[choose,:,ref.names.index('direct')],estimated.posterior[:,:,0])
    for tag in HEAD:np.testing.assert_array_equal(ref.head[tag][choose],estimated.head[tag])
    r=io.note(io.HOME/io.POST/'summary.json',io.PIN)['roles'][str(k)]
    old=io.ROOT/'results'/io.RAW
    proof=io.note(old/f'{k}.json',r['receipt'])
    demand(sha(old/f'{k}.npz')==proof['answer']['packet'],'Altered archive')
    with np.load(old/f'{k}.npz',allow_pickle=False)as z:
        for key in ('raw','neutral','fp'):
            np.testing.assert_array_equal(z[key][choose],getattr(estimated,key))
    return k,dict(rows=len(ix),verified=len(ix)*2117*9,sha=pin,seconds=data['elapsed'],
        total=time.monotonic()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)


def run(mode):
    started=time.monotonic()
    home=io.directory(io.HOME/io.token())
    threads=int(os.environ['THREADS'])//4
    demand(mode in ('probe','full')and 4<=threads<=6 and os.environ.get('CUDA_VISIBLE_DEVICES')=='-1',
           'CPU audit only')
    tasks=[(k,mode=='probe',threads)for k in range(4)]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
        result=dict(pool.map(trial,tasks))
    d=dict(elapsed=time.monotonic()-started,weight=local.base.MODEL,bank=local.base.RELEASE,
      script=sha(__file__),implementation=sha(local.__file__),source=WORDS,original=io.PIN,
      labels=False,biology=False,archives=['broad.npy','library.npz','measured.npy'],fields=sorted(local.FIELDS),
      role=result,mode=mode,n=sum(v['rows']for v in result.values()),exact=sum(v['verified']for v in result.values()))
    print('Local-only identity',d['exact'],io.save(home/'summary.json',d),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
