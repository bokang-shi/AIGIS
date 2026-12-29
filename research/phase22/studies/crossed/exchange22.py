"""Separate molecular, receptor and interaction terms of cross-source fits.

Reproduce the archived held scores before applying any marginal correction.
All partners used for centring come exclusively from the training intersection.
"""
from pathlib import Path
import sys,time,os
import numpy as np
from scipy.linalg import cho_solve,cho_factor
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from readthrough22 import scale,demean,shrink_axis,unpack,ROOT,rows,b
TRAINER='124ab1af319eebe95e767e57b36d4237a915abfc1433b6e219d85004acc802bc'
PLAN=Path(__file__).with_name('EXCHANGE.md')
def axis(projections,side,train,anchors):
    unique=np.unique(train)
    raw=[];lift=[]
    for role,w in [('reference',.4),('signed',.3),('conditional',.3)]:
        base=side+'_'+role
        u=projections[base]
        if role!='reference':u=.70*u+.30*projections[base+'_other']
        v=rows(scale(u,unique))
        raw.append(w*scale(v@v[anchors].T,train))
        if role!='reference':lift.append(np.sqrt(np.float32(w))*v)
    return sum(raw),np.column_stack(lift),scale(projections[side+'_rates'],unique)
def matrix(projections,d,p,options):
    model_d,model_p=options
    left,lc,rate_d=model_d;right,rc,rate_p=model_p
    def fit(x):
        return np.stack([x.mean(0),x.std(0)])
    def apply(x,w):
        y=(x-w[0])/w[1].clip(1.e-5)
        return np.where(w[1]>.00001,y.clip(-5.,5.),0.).astype('f')
    def get(u,v):
        a=lc[u]*rc[v]
        return left[u]*right[v],a,a.sum(1,keepdims=True),np.column_stack([
             projections['ax_'+key][u,v] for key in ('rate','support','reported','positive')])
    params=[fit(x)for x in get(d,p)]
    def design(u,v):
        match,align,total,context=[apply(x,pr)for x,pr in zip(get(u,v),params)]
        return np.column_stack([.67*shrink_axis(left[u]),.67*shrink_axis(right[v]),
             shrink_axis(match),.78*shrink_axis(align),.30*total,
             shrink_axis(rate_d[u]),shrink_axis(rate_p[v]),.45*context])
    return design

def coefficients(x,y,d,p):
    design=np.column_stack([x,y]).astype('f')
    moments=[]
    for axis0 in (None,d,p):
        v=design if axis0 is None else demean(design,axis0)
        moments.append(v.T@v)
    system=np.stack(moments)
    values=[]
    for w,l2 in [([1,0,0],12.),([.30,1.,1.],8.),([.18,2.4,.05],7.),([.18,.05,2.4],7.)]:
        gram=np.tensordot(np.asarray(w,'f'),system,axes=1)
        gram.flat[::len(gram)+1]+=l2
        beta=cho_solve(cho_factor(gram[:-1,:-1],lower=True,check_finite=False),gram[:-1,-1],check_finite=False)
        values.append(beta)
    return np.column_stack(values)
def assess(projections,z,i,j,seed,expected,N=64):
    d=z['drug'];p=z['t']
    rng=np.random.default_rng(seed)
    anchors=i[rng.choice(len(i),192,replace=False)]
    a=axis(projections,'d',d[i],d[anchors])
    h=axis(projections,'t',p[i],p[anchors])
    design=matrix(projections,d[i],p[i],(a,h))
    y=z['y'][i].astype('f');y=2.*(y-y.mean())
    beta=coefficients(design(d[i],p[i]),y,d[i],p[i])
    replay=design(d[j],p[j])@beta
    err=float(abs(replay-expected).max())
    assert err<=.00008,err
    # The sample of complementary training partners does not depend on
    # the observed test addresses. Evaluate each held identity exactly once.
    sampled_d=rng.choice(np.unique(d[i]),N,replace=False)
    sampled_t=rng.choice(np.unique(p[i]),N,replace=False)
    ad,di=np.unique(d[j],return_inverse=True);at,ti=np.unique(p[j],return_inverse=True)
    def cross(u,v,side):
        lhs=np.repeat(u,len(v));rhs=np.tile(v,len(u))
        x=np.vstack([design(lhs[k:k+3072],rhs[k:k+3072])@beta for k in range(0,len(lhs),3072)])
        return x.reshape(len(u),len(v),4).mean(side,dtype='d')
    mean=cross(sampled_d,sampled_t,1).mean(0)
    drug=cross(ad,sampled_t,1)[di.ravel()]-mean
    prot=cross(sampled_d,at,0)[ti.ravel()]-mean
    interaction=expected-drug-prot-mean
    np.testing.assert_allclose(interaction+drug+prot+mean,expected,atol=1.e-6)
    return dict(whole=expected,ligand=drug,receptor=prot,remainder=interaction,mean=mean,
        partner_d=sampled_d,partner_t=sampled_t),err
def coordinates(z,i,j):
    d=z['drug'];p=z['t']
    u=np.unique(d[i]);v=np.unique(p[i]);out={}
    for label in ['signed','permuted','presence','conditional']:
        for key,weight in [('mix',.70),('wide',0.),('original',1.)]:
            def mapaxis(role,train,ids):
                a=BANK[role+'_'+label]
                other=BANK[role+'_'+label+'_other']
                return rows(scale(weight*a+(1-weight)*other,train))[ids]
            x=mapaxis('d',u,d[j]);y=mapaxis('t',v,p[j])
            out[key+'_'+label]=(x*y).sum(1)
    return out

def work(task):
    sd,c=task;started=time.monotonic()
    z=DATA[sd];i,j=b.cut(z['fold'],c);b.disjoint(z,i,j)
    key=DEST/f'{sd}_{c:02d}'
    stamp=key.with_suffix('.json');stored=key.with_suffix('.npz')
    cfg=dict(sd=sd,cell=c,train=b.digest(i),held=b.digest(j),labels=b.digest(z['y'][i]),code=CODE,source=SIGN)
    if stamp.is_file():
        card=b.get(stamp)
        assert card['cfg']==cfg and b.sha(stored)==card['packet']
        return card['seconds']
    fixed=coordinates(z,i,j);out={};errors=[];parents={}
    for rep in range(4):
        original=PATH/f'{sd}_{c:02d}_{rep}'
        h=original.with_suffix('.json');doc=b.get(h);source=original.with_suffix('.npz')
        expected=dict(cfg,rep=rep,code=TRAINER)
        assert doc['cfg']==expected and not doc['held_outcomes']and b.sha(source)==doc['issued']
        parents[str(rep)]=b.sha(h)
        raw=b.array(source,['combined','ax_signed','i','j'])
        np.testing.assert_array_equal(raw['i'],i);np.testing.assert_array_equal(raw['j'],j)
        np.testing.assert_allclose(raw['ax_signed'],fixed['mix_signed'],rtol=0,atol=2.e-6)
        item,err=assess(BANK,z,i,j,doc['seed'],raw['combined'])
        for k,x in item.items():out.setdefault(k,[]).append(x)
        errors.append(err)
    matrices={k:np.stack(x)for k,x in out.items()}
    b.save(stored,**fixed,**matrices,i=i,j=j)
    dt=round(time.monotonic()-started,3)
    b.write(stamp,dict(cfg=cfg,parents=parents,packet=b.sha(stored),plan=b.sha(PLAN),max_error=errors,
              n=len(j),training=len(i),seconds=dt,held_labels=False))
    if c%3==0:b.log('EXACT',sd,c,max(errors),dt)
    return dt
def run(tag,series,atlas,prior,start,stop):
    global DEST,SIGN,DATA,BANK,CODE,PATH
    assert TRAINER==b.sha(Path(__file__).with_name('readthrough22.py'))
    BANK,SIGN=unpack(tag,atlas)
    DATA={sd:b.pack(tag,sd)for sd in b.SEEDS}
    DEST=ROOT/'models/crossed'/series/tag;DEST.mkdir(exist_ok=True,parents=True)
    PATH=ROOT/'models/crossed'/prior/tag
    CODE=b.sha(Path(__file__))
    worklist=[(b.SEEDS[j//16],j%16)for j in range(int(start),int(stop))]
    with threadpool_limits(1):
        with ProcessPoolExecutor(max_workers=min(b.THREADS,len(worklist)),mp_context=mp.get_context('fork'))as pool:
            times=list(pool.map(work,worklist,chunksize=1))
    b.log('DONE',tag,series,len(times),sum(times))
if __name__=='__main__':run(*sys.argv[1:])
