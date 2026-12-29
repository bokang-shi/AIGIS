"""First-series discovery with a target-level prior and two-way competition."""
from pathlib import Path
from types import SimpleNamespace as NS
import os,sys,json,time,gc
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from risk22 import ROOT,HOME,THREADS,HISTORY,sha,log,read,receipt,save,original,traits,edges,molecule
from compare22 import SET,historical
from support22 import stamp
PLAN=Path(__file__).with_name('PULSE.md')
ROUTES={'full':[0,1,2,3,4,5,6],'control':[0,1,2,3,4,5,7],
        'function':[0,1,2],'sequence':[3,4],'region':[5,6],'donor':[0,1,2,3,4,5,6]}
MODEL=HOME/'models/discovery'
AXIS=20429
SEED=2301691
def fit(tag):
    path=MODEL/tag
    path.mkdir(parents=True,exist_ok=True)
    tables=[];source={};events=[]
    for y in (2017,2018,2019):
        z=original(y,-1)
        hit=np.bincount(z.positive,minlength=len(z.risk))
        act=np.bincount(z.positive,weights=z.active,minlength=len(z.risk))
        m=traits(z,edges(z))
        assert (hit>=act).all() and np.isfinite(m).all()
        tables.append(m)
        source[str(y)]=dict(stamp=z.stamp,registered=int((hit>0).sum()),active=int((act>0).sum()),
                        risk=len(m),records=int(hit.sum()))
        events.append(np.column_stack((hit>0,act>0,hit,act)))
    data=np.concatenate(tables);t=np.concatenate(events)
    assert int(t[:,2].sum())==6956
    files={}
    for j,label in enumerate(['first','active']):
        y=t[:,j].astype(int)
        param={'objective':'binary','num_leaves':9,'max_depth':4,'learning_rate':.051,
               'min_data_in_leaf':55,'min_sum_hessian_in_leaf':.015,'lambda_l2':.4,
               'feature_fraction':.6,'num_threads':min(THREADS,8),'force_col_wise':True,
               'verbosity':-1,'deterministic':True,'seed':SEED+39*j}
        theta=LogisticRegression(C=.028,max_iter=800,tol=1.e-8,solver='lbfgs').fit(data,y)
        ck=path/(label+'.npz')
        files[ck.name]=save(ck,beta=theta.coef_.astype('f'),bias=theta.intercept_.astype('f'))
        for a in range(3):
            param['feature_fraction_seed']=3321+a
            booster=lgb.train(param,lgb.Dataset(data,label=y),num_boost_round=122)
            dst=path/f'{label}_{a}.txt'
            booster.save_model(str(dst));files[dst.name]=sha(dst)
        log('FITTED',label,len(data),int(y.sum()))
    s=receipt(path/'signed.json',dict(history=HISTORY,code=sha(__file__),plan=sha(PLAN),sources=source,
                            model=files,through=2019,held_labels=False))
    log('READY',s,source)
def opportunity(tag,z):
    path=MODEL/tag;ledger=path/'signed.json'
    m=json.loads(ledger.read_text())
    assert m['code']==sha(__file__)and m['history']==HISTORY and m['plan']==sha(PLAN)
    assert m['through']==2019 and not m['held_labels']and all(sha(path/k)==v for k,v in m['model'].items())
    data=traits(z,edges(z))
    fields=[]
    for name in ('first','active'):
        key=name+'.npz'
        reg=read(path/key,m['model'][key])
        linear=(data@reg.beta.T+reg.bias).ravel()
        trees=np.mean([lgb.Booster(model_file=str(path/f'{name}_{a}.txt')).predict(
             data,raw_score=True,num_threads=min(8,THREADS))for a in range(3)],0)
        fields.append(np.stack([linear.clip(-16.,-1.),trees.clip(-16.,-1.)]))
    return np.stack(fields).astype('f'),sha(ledger)
def route(z,name):
    base=edges(z);w=base.copy()
    choice=np.asarray(ROUTES[name])
    w=w[:,choice];ids=z.index[:,choice]
    # Redistribute weight within each receptor among its supported paths.
    v=np.asarray([.7,.87,.52,1.,1.12,1.15,1.15,1.15],'f')[choice]
    w*=v[None,:,None]
    k=sp.csr_matrix((w.ravel(),ids.ravel(),np.arange(0,w.size+1,w.shape[1]*w.shape[2])),
                       shape=(len(z.risk),len(z.source)))
    k.sum_duplicates();k.eliminate_zeros()
    k=sp.diags(1./np.sqrt(np.asarray(k.power(2).sum(1)).ravel().clip(.008)))@k
    return k.astype('f').tocsr()
def rates(m):
    # Central and tail moments of the annual column. No test measurements.
    mu=m.mean(0,dtype='d').astype('f')
    m-=mu
    sd=np.sqrt(np.einsum('ij,ij->j',m,m,dtype='d')/len(m)).astype('f')
    m/=np.maximum(sd,.30)
    np.clip(m,-3.,7.,out=m)
    tail=np.zeros(m.shape[1]);acc=np.zeros_like(tail)
    for o in range(0,len(m),384):
        x=m[o:o+384]
        tail+=np.count_nonzero(x>3.,axis=0)
        acc+=np.exp(1.3*x).sum(0,dtype='d')
    rare=np.log((tail+12.)/(len(m)*.005+12.))
    dens=np.log(acc/len(m)).clip(.0,6.)
    return rare.astype('f'),dens.astype('f')
def evidence(z,donors,name,rewrite):
    k=route(z,name)
    x=donors if name!='donor'else donors[:,z.exchange]
    if rewrite:
        cov=(k.T@k).toarray().astype('f')
        diag=np.diag(cov)
        scale=np.median(diag[diag>0])
        penalty=np.float32(max(.5,.65*scale))
        cov.flat[::len(cov)+1]+=penalty
        chol=cho_factor(cov,lower=True,check_finite=False)
        x=cho_solve(chol,x.T,check_finite=False).T*penalty
    out=np.empty((len(x),k.shape[0]),'f')
    for a in range(0,len(x),384):
        out[a:a+384]=(k@np.ascontiguousarray(x[a:a+384].T)).T
    assert np.isfinite(out).all()
    return out
def leaders(score):
    idx=np.argpartition(-score,31,axis=1)[:,:32]
    v=np.take_along_axis(score,idx,1)
    o=np.lexsort((idx,-v),axis=1)
    return np.take_along_axis(idx,o,1),np.take_along_axis(v,o,1)
def issue(tag,output):
    y=2020+int(os.environ['SLOT']);start=time.monotonic()
    assert y in (2021,2022,2023)
    z=original(y,-1);h=historical()
    np.testing.assert_array_equal(z.row,h.row[h.year==y])
    np.testing.assert_array_equal(z.risk,h.dated[y-2021]['risk'])
    prior,certificate=opportunity(tag,z)
    dest=ROOT/output;dest.mkdir(exist_ok=True,parents=True)
    file=dest/f'{y}.json'
    cfg=dict(version=sha(__file__),plan=sha(PLAN),year=y,cohort=SET,axis=z.stamp,
            inputs=certificate,prior=stamp(prior),labels=False)
    if file.exists():
        r=json.loads(file.read_bytes())
        assert r['cfg']==cfg and r['packet']==sha(file.with_suffix('.npz'))
        return
    fields=molecule(z,False)
    v=(.40*fields[:,:,2]+.25*fields[:,:,1]+.18*fields[:,:,0]+.17*fields[:,:,3])
    del fields
    x=.55*prior[:,0].mean(0)+.45*prior[:,1].mean(0)
    x-=x.mean()
    a=prior[1].mean(0);a-=a.mean()
    tie=np.random.default_rng(SEED+1).uniform(-1.e-5,1.e-5,len(x)).astype('f')
    xpos=prior[0].mean(0);xpos-=xpos.mean()
    perm=np.random.default_rng(SEED+y).permutation(len(v))
    n=len(z.row);orders={};scores={};checks={}
    def slate(key,f):
        assert key not in orders
        ranking=np.empty((n,32),'i2');support=np.empty((n,4),'f')
        for t in range(0,n,256):
            sl=slice(t,min(n,t+256))
            raw=f(sl)
            # Break structural ties in every arm with one receptor priority.
            ix,val=leaders(raw+tie)
            ranking[sl]=z.risk[ix]
            support[sl]=np.column_stack((val[:,0],val[:,0]-val[:,1],val[:,0]-val[:,9],x[ix[:,0]]))
        assert np.isfinite(support).all()and (np.diff(np.sort(ranking,axis=1),axis=1)>0).all()
        orders[key]=ranking;scores[key]=support
    for label,base in [('first',xpos),('active',a),('opportunity',x)]:
        slate(label,lambda sl:np.broadcast_to(base,(sl.stop-sl.start,len(x))))
    log('STARTED',y,len(x),len(v),round(time.monotonic()-start,3))
    for name in ROUTES:
        for rewrite in ([False,True]if name in ['full','control','donor']else[True]):
            g=evidence(z,v,name,rewrite)
            tail,density=rates(g)
            key=name+('_inverse'if rewrite else '_direct')
            checks[key]=dict(shift=stamp(tail),density=stamp(density))
            first=x-0.63*density+.34*tail
            slate(key,lambda sl:first+1.05*g[sl])
            if name=='full':
                slate(key+'_field',lambda sl:g[sl]-density/1.3)
                slate(key+'_sharp',lambda sl:a+1.32*g[sl]-density)
                slate(key+'_prior',lambda sl:x+.46*g[sl])
                slate(key+'_shift',lambda sl:x+1.20*g[sl]+.80*tail)
                slate(key+'_query',lambda sl:first+1.05*g[perm[sl]])
                # Exact exchangeability of the row control.
                assert np.array_equal(orders[key+'_query'],orders[key][perm])
            log('CREATED',y,key,len(orders),round(time.monotonic()-start,2))
            del g;gc.collect()
    names=list(orders)
    packet=save(file.with_suffix('.npz'),compressed=True,row=z.row,risk=z.risk,prior=prior,
               names=np.asarray(names),orders=np.stack(list(orders.values()),1),
               scores=np.stack(list(scores.values()),1),permutation=perm)
    log('SEALED',receipt(file,dict(cfg=cfg,packet=packet,names=names,profiles=checks,
                          seconds=time.monotonic()-start)))
if __name__=='__main__':
    with threadpool_limits(limits=min(THREADS,8)):
        if sys.argv[1]=='fit':fit(sys.argv[2])
        else:issue(*sys.argv[2:4])
