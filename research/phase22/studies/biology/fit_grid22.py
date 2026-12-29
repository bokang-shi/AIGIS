"""Four independent omission refits per receptor graph on the fixed target universe."""
from pathlib import Path
import os,sys,time,json,multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
from cohort22 import (package,precedent,approved,plus,inputs,project,BASE,FAST,HOME,MODELS,THREADS,
                      PLAN,T,N,log,sha,signed,save,note,load,PINS)
OLD={'direct':'direct','biology':'protein','matched':'scrambled','union':'consensus','panel':'panel'}
CLOCK=time.monotonic
def prepare(name,graph,axis,gram):
    if name=='direct':return None
    key=name.split('.')[0]
    a=FAST/'bGramA'/(key+'.npy')
    assert sha(a)==gram['matrices'][key]
    kernel=np.load(a,allow_pickle=False)
    if name!=key:
        effect=name.split('.')[1]
        placement=axis[effect if not effect.startswith('null')else 'placement']
        np.testing.assert_array_equal(np.sort(placement),np.arange(T))
        if effect.startswith('null'):
            assert key in ('augmented','union')and effect in ('nullbio','nullpanel')
            def fetch(item):
                path=a.parent/(item+'.npy')
                assert sha(path)==gram['matrices'][item]
                return np.load(path,allow_pickle=False)
            bio=fetch('biology'if key=='union'else'full')
            panel=fetch('panel')
            np.testing.assert_array_equal(.55*bio+.45*panel,kernel)
            if effect=='nullbio':bio=bio[np.ix_(placement,placement)]
            if effect=='nullpanel':panel=panel[np.ix_(placement,placement)]
            kernel=.55*bio+.45*panel
        else:kernel=kernel[np.ix_(placement,placement)]
    target=np.empty((N,T,17),'f')
    def subset(i):
        sl=slice(i,min(i+24,N))
        a,h=project(graph,kernel,inputs(data,sl))
        target[sl]=plus(direct[sl],a,h)
        return i
    with threadpool_limits(1,user_api='blas'):
        with ThreadPoolExecutor(max_workers=min(12,THREADS))as pool:
            for i in pool.map(subset,range(0,N,24)):
                if i%6120==0:log('PROJECTED',name,i)
    return target

def packed(i,t=None):
    index=(i,t) if t is not None else i
    v=direct[index]
    return v if extra is None else np.concatenate((v,extra[index]),axis=-1)
def fit(k):
    old=precedent(p,k)
    ix,t,obs,weights,held,proof=approved(p,data,k)
    cfg=old['models'][OLD.get(name,'protein')]
    params=dict(cfg['params'])
    params['num_threads']=workers
    mat=packed(ix,t)
    y=(obs>0).astype('f')
    assert mat.shape==(cfg['rows'],cfg['columns'])and y.sum()==cfg['positive']and np.isfinite(mat).all()
    log('FIT',name,k,len(ix),int(y.sum()),workers)
    ds=p.lgb.Dataset(mat,label=y,weight=weights)
    m=p.lgb.train(dict(params),ds,num_boost_round=cfg['rounds'])
    dst=MODELS/unit/f'role{k}.txt'
    dst.parent.mkdir(exist_ok=True,parents=True)
    h=p.c.write(dst,lambda f:f.write(m.model_to_string().encode()))
    check=p.lgb.Booster(model_file=str(p.c.pin(dst,h)))
    idx=np.linspace(0,len(y)-1,447,dtype=int)[::-1]
    a=m.predict(mat[idx],raw_score=True,num_threads=workers)
    p.c.eq(a,check.predict(mat[idx],raw_score=True,num_threads=1))
    compare=OLD.get(name)
    sample=p.c.sig(a)
    if compare:log('FIT REPLAY',name,k,sample==cfg['sample'])
    del ds,m,mat
    scores=np.empty((len(held),T),'f2')
    for i in range(0,len(held),48):
        sl=slice(i,i+48)
        vals=packed(held[sl])
        scores[sl]=check.predict(vals.reshape(-1,vals.shape[2]),raw_score=True,
                                 num_threads=workers).reshape(len(vals),T).astype('f')
        if not i:
            test=vals[0,[9,1,8,9,1486]]
            np.testing.assert_array_equal(scores[0,[9,1,8,9,1486]],
                 check.predict(test,raw_score=True,num_threads=1).astype('f').astype('f2'))
    assert np.isfinite(scores).all()
    memo=dict(sample=sample,role=k,positive=int(y.sum()),config=params,trees=cfg['rounds'],
              training=proof,held=len(held),model=h,rows=p.c.sig(data['q'][held]),
              baseline=PINS[k],held_labels=0,compared=compare)
    if compare:
        ref=load(p.packet(k)[0].with_suffix('.npz'),old['packet'],['q','eligible','raw','names'])
        p.c.eq(ref['q'],data['q'][held])
        p.c.eq(ref['eligible'],data['eligible'])
        expected=ref['raw'][:,:,list(ref['names']).index(compare)]
        delta=scores.astype('f')-expected
        log('REPLAY',name,k,int((delta!=0).sum()),float(np.abs(delta).max()))
        np.testing.assert_array_equal(scores,expected)
        memo['verified_replay']=True
    log('COMPLETE',name,k,memo['held'])
    return held,scores,memo
import functools
@functools.lru_cache(1)
def common(base,pin,inode,size,ctime):
    assert sha(base)==pin
    return np.load(base,mmap_mode='r',allow_pickle=False)

def run(label,key,a,b):
    global p,data,direct,extra,workers,name,unit
    start=CLOCK()
    p=package()
    unit=label;name=key
    assert THREADS>=4 and not THREADS%4
    workers=THREADS//4
    root=BASE/unit
    assert not (root/'verified.json').exists()
    frame=signed(BASE/'bFrameA/verified.json',a)
    gram=signed(BASE/'bGramA/verified.json',b)
    assert frame['plan']==gram['plan']==sha(PLAN)
    assert not frame['labels'] and not gram['labels']
    assert frame['helper']==sha(Path(__file__).with_name('cohort22.py'))
    data=load(BASE/'bFrameA/indices.npz',frame['indices'])
    axis=load(BASE/'bGramA/axis.npz',gram['axis'])
    np.testing.assert_array_equal(axis['axis'],data['eligible'])
    base=FAST/'bFrameA/base.npy'
    stat=base.stat()
    direct=common(base,frame['derived'],stat.st_ino,stat.st_size,stat.st_ctime_ns)
    assert direct.shape==(N,T,83)
    extra=None
    extra=prepare(name,p,axis,gram)
    log('DESIGN',name,CLOCK()-start)
    estimates=np.full((N,T),np.nan,'f2')
    roles={}
    with mp.get_context('fork').Pool(4) as pool:
        for held,z,d in pool.imap_unordered(fit,list(range(4))):
            assert np.isnan(estimates[held]).all()
            estimates[held]=z
            roles[d['role']]=d
    assert np.isfinite(estimates).all()and len(roles)==4
    log('ISSUE',name,CLOCK()-start)
    kept=save(root/'issued.npz',q=data['q'],eligible=data['eligible'],fold=data['fold'],raw=estimates)
    h=p.c.save(root/'verified.json',dict(job=os.environ['PBS_JOBID'],release=os.environ['REL'],
        version=p.lgb.__version__,frame=a,gram=b,plan=sha(PLAN),code=sha(__file__),name=name,unit=unit,
        roles=roles,scores=kept,held_labels=0,seconds=CLOCK()-start))
    log('SEALED',name,h,kept,CLOCK()-start)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):
        run(*sys.argv[1:])
