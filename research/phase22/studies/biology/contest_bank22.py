"""Project historical receptor views once before multi-objective fits."""
from pathlib import Path
import os,sys,time,numpy as np
from threadpoolctl import threadpool_limits
import fit_grid22 as f
from cohort22 import BASE,FAST,THREADS,N,T,package,load,sha,signed,note,log,PLAN
from survey22 import PINS,KEYS,source
STUDY=Path(__file__).with_name('TOURNAMENT.md')
REAL=(36,39,38,7,27)
MOVED=(37,49,48,8,28)
DESIGNS={
    'direct':(), 'functional':(36,), 'annotation':(39,),
    'multiview':REAL, 'matched':MOVED,
    'combined':REAL+(4,), 'moveprotein':MOVED+(4,), 'movepanel':REAL+(40,),
    'assay':(4,), 'moved':MOVED+(40,), 'focus':(36,39), 'placebo':(37,49)}
INDEX=tuple(sorted({i for v in DESIGNS.values() for i in v}))
def data():
    frame=signed(BASE/'bFrameA/verified.json',PINS[0]);gram=signed(BASE/'bGramA/verified.json',PINS[1])
    assert frame['plan']==gram['plan']==sha(PLAN)
    assert not frame['labels'] and not gram['labels']
    assert frame['helper']==sha(Path(__file__).with_name('cohort22.py'))
    f.data=load(BASE/'bFrameA/indices.npz',frame['indices'])
    axis=load(BASE/'bGramA/axis.npz',gram['axis'])
    np.testing.assert_array_equal(axis['axis'],f.data['eligible'])
    assert len(f.data['q'])==N and 15874 not in f.data['q']
    base=FAST/'bFrameA/base.npy'
    assert sha(base)==frame['derived']
    f.direct=np.load(base,mmap_mode='r',allow_pickle=False)
    assert f.direct.shape==(N,T,83)
    return axis,gram
def stamp(i):
    return dict(view=KEYS[i],input=PINS,prior=source(i),plan=sha(STUDY),
                worker=sha(__file__),features=sha(f.__file__),labels=False)
def open_views(unit,key):
    out={}
    for i in DESIGNS[key]:
        p=BASE/unit/f'view{i}.json'
        q=FAST/unit/f'view{i}.npy'
        pin=sha(p);v=signed(p,pin);assert v['config']==stamp(i)
        assert sha(q)==v['output']
        x=np.load(q,mmap_mode='r',allow_pickle=False)
        assert x.shape==(N,T,17) and x.dtype==np.float32
        out[i]=(x,pin)
    return out
def work(unit,slot):
    start=time.monotonic()
    p=package()
    axis,gram=data()
    root=BASE/unit;dest=FAST/unit
    root.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    for i in INDEX[slot-1::4]:
        a=root/f'view{i}.json';b=dest/f'view{i}.npy'
        config=stamp(i)
        if a.exists():
            rec=signed(a,sha(a));assert rec['config']==config and sha(b)==rec['output']
            continue
        tmp=b.with_suffix('.part')
        y=f.prepare(KEYS[i],p,axis,gram)
        assert y.dtype==np.float32 and y.shape==(N,T,17)
        for first in range(0,N,600):assert np.isfinite(y[first:first+600]).all()
        with tmp.open('wb')as stream:np.save(stream,y)
        tmp.replace(b)
        h=note(a,dict(config=config,output=sha(b),shape=list(y.shape),
                      program=os.environ['REL'],job=os.environ['PBS_JOBID']))
        log('STORED',KEYS[i],h,round(time.monotonic()-start,2))
        del y
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):work(sys.argv[1],int(sys.argv[2]))
