"""Refit native learners with top-ten utility or a two-part reporting model."""
import os,sys,time,json,subprocess,ctypes as ct,gc
from pathlib import Path
import numpy as np
import lightgbm as lgb
from io22 import THREADS,MODEL,OUT,load,note,sha,save,log,read,groups,provenance

def library():
    source=Path(__file__).with_name('utility22.cpp')
    lib=Path(os.environ['TMPDIR'])/('metric_'+str(os.getpid())+'.so')
    subprocess.run(['g++','-O3','-std=c++17','-fopenmp','-fPIC','-shared',str(source),'-o',str(lib)],check=True)
    j=ct.CDLL(str(lib));f=j.derivatives22
    f.restype=None
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*4+[ct.c_double]*4+[ct.c_void_p]*2
    gain=j.gain22;gain.restype=ct.c_double
    gain.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_int]
    # Check the analytic lambda weights against every candidate exchange
    # on small lists including ties, absent positives and outside the cut.
    rng=np.random.default_rng(20379)
    for k in [1,4,10]:
        for _ in range(42):
            y=rng.integers(0,2,15)
            def ap(y):return float(np.sum(y[:k]*y[:k].cumsum()/np.arange(1,k+1)))
            orig=ap(y)
            z=np.arange(1,16);inv=(z<=k)/z
            phi=y.cumsum()*inv+(y*inv)[::-1].cumsum()[::-1]-y*inv
            for p in np.flatnonzero(y):
                for m in np.flatnonzero(1-y):
                    alt=y.copy();alt[p]=0;alt[m]=1
                    assert abs(gain(p+1,m+1,phi[p],phi[m],k)-abs(orig-ap(alt)))<2.e-12
    return f

def objective(t,f,params):
    y=np.ascontiguousarray(t['y'],dtype='i1');n,m=y.shape
    size=np.ascontiguousarray(t['size'],dtype='d');weight=np.ascontiguousarray(groups(t['group']),'d')
    assert 10<m<256 and min(size)>=1 and weight.shape==size.shape==(n,)
    def fun(scores,data):
        s=np.ascontiguousarray(scores,dtype='d');g=np.empty_like(s);h=np.empty_like(s)
        assert s.size==y.size
        f(n,m,10,THREADS,s.ctypes.data,y.ctypes.data,size.ctypes.data,weight.ctypes.data,*params,g.ctypes.data,h.ctypes.data)
        assert h.min()>0 and np.isfinite(g).all()
        return g,h
    return fun

def fit(fr,pin,name,k,kind):
    start=time.time();root=MODEL/name/str(k);root.mkdir(exist_ok=True,parents=True)
    result=OUT/name;result.mkdir(exist_ok=True,parents=True)
    src=provenance(__file__)
    marker=result/f'{k}.json'
    if marker.exists():
        rec=json.loads(marker.read_text())
        assert rec['code']==src['code'] and rec['pin']==pin and rec['packet']==sha(result/f'{k}.npz')
        assert all(sha(root/f)==s for f,s in rec['models'].items())
        return
    t,v=read(fr,pin,k)
    log('TRAIN',kind,k,len(t['q']),lgb.__version__)
    y=t['y'];n,m=y.shape;h=t['x'].shape[2]
    weight=np.broadcast_to(groups(t['group'])[:,None],y.shape).astype('f').ravel()
    X=t.pop('x').reshape(-1,h).astype('f')
    T=v.pop('x').reshape(-1,h).astype('f')
    cfg=dict(metric='None',learning_rate=.055,num_leaves=31,min_data_in_leaf=110,min_sum_hessian_in_leaf=1.2,
        max_bin=79,max_depth=8,max_delta_step=1.1,lambda_l2=4.9,feature_fraction=.73,
        num_threads=THREADS,deterministic=True,force_col_wise=True,seed=192411+k,verbosity=-1)
    forecasts={};models={};timing={};recipes={}
    def emit(booster,route,checkpoint=-1):
        label=route+('.'+str(checkpoint) if checkpoint>0 else '')
        p=root/(label+'.txt')
        if checkpoint<0:
            tmp=p.with_suffix('.partial')
            tmp.write_bytes(booster.model_to_string().encode('utf-8'));tmp.replace(p)
            models[p.name]=sha(p)
            restored=lgb.Booster(model_file=str(p))
            np.testing.assert_array_equal(restored.predict(T[:500],raw_score=True,num_threads=1),
                booster.predict(T[:500],raw_score=True,num_threads=THREADS))
        val=booster.predict(T,raw_score=True,num_iteration=checkpoint,num_threads=THREADS)
        assert np.isfinite(val).all()
        forecasts[label]=val.reshape(len(v['q']),m).astype('f')
        timing[label]=time.time()-start;log('MODEL',k,label,round(timing[label],1))
    def dataset(values,w=weight):
        return lgb.Dataset(X,label=values.ravel().astype('f'),weight=w,free_raw_data=False)
    if kind=='utility':
        fun=library()
        data=dataset((y>0)/t['size'][:,None])
        initial=lgb.train(dict(cfg,objective='cross_entropy'),data,num_boost_round=140,keep_training_booster=True)
        emit(initial,'seed')
        for policy,params in [('utility',(.17,1.,.025,.07)),('early',(.10,1.,.35,.02)),
            ('guard',(.11,2.8,.035,.16)),('recover',(.07,1.,.04,.52))]:
            opt=dict(cfg,objective=objective(t,fun,params),learning_rate=.027,num_leaves=19,
                     lambda_l2=6.,seed=56188+k)
            recipes[policy]=params
            model=lgb.train(opt,data,num_boost_round=155,init_model=initial)
            assert model.current_iteration()==295
            for niter in [180,225,-1]:emit(model,policy,niter)
            del model;gc.collect()
    elif kind=='factor':
        for idx,(name,labels,use) in enumerate([
            ('seen',y!=0,weight),('active',y>0,weight),('weak',y<0,weight),
            ('fraction',(y!=0)/t['size'][:,None],weight),
            ('conditional',y>0,weight*(y.ravel()!=0)),
            ('diluted',y>0,weight*np.where(y.ravel()==0,.08,1.).astype('f'))]):
            data=dataset(labels,use)
            opt=dict(cfg,objective='cross_entropy',max_depth=7,num_leaves=21 if idx>=4 else 39,
                     min_data_in_leaf=74,seed=20164+idx*150+k)
            model=lgb.train(opt,data,num_boost_round=270)
            for niter in [100,165,-1]:emit(model,name,niter)
            del data,model;gc.collect()
    else:raise ValueError(kind)
    packet=save(result/f'{k}.npz',q=v['q'],base=v['base'],ids=v['ids'],axis=v['axis'],**forecasts)
    receipt=dict(**src,kind=kind,k=k,frames=fr,pin=pin,models=models,packet=packet,timing=timing,
                 recipes=recipes,labels_opened=False,training=len(y),issued=len(v['q']),seconds=time.time()-start)
    log('SEALED',k,note(marker,receipt))

if __name__=='__main__':
    frames,pin,name,kind=sys.argv[1:]
    fit(frames,pin,name,int(os.environ['SLOT'])-1,kind)
