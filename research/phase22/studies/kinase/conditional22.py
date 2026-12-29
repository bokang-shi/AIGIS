"""Infer conditional response links between kinases from other measured studies."""
from pathlib import Path
import sys
import numpy as np
import faulthandler
faulthandler.enable()
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import elite_read22 as e
from elite_read22 import u,a,sha,note,save,log

PLAN=Path(__file__).with_name('CONDITIONAL.md')
PREV='95219baed808c2b17d16b96a747aa7b87f9ca2d994a53e79ba2c95dab37558a2'
FIRST='precision_soft_12'
SIZE=424


def norm(x):
    y=x-x.mean(1,keepdims=True)
    return np.clip(y/(.001+y.std(1,keepdims=True)),-5.,5.)


def prior():
    assert sha(e.__file__)==PREV
    base,head,fields,pins=e.collect('kEliteA')
    # Reconstruct the exact nested-activity tournament without any competitor.
    cells=[]
    for kind in ['nested','aligned','projected']:
        cells.append([a.std(fields[f'{kind}__{objective}__head'])for objective in e.d.OBJECTIVES])
    active,continuous=np.mean(cells,axis=0)
    local=.65*active+.35*continuous
    # Average each task across conditions first, as in the original scorer.
    x=a.std(base['nested__active__gated']).copy()
    x[np.arange(len(x))[:,None],head]+=.24*local
    return x,base,pins


def graphs(y,reg,source,groups):
    # Only interior training responses and receptor metadata are passed.
    mask=np.isfinite(y)
    level=np.nan_to_num(y,nan=0.).clip(0.,100.)/100.
    hot=(y>65.).astype('d')
    I=np.eye(SIZE)
    weights=np.ones(len(y))
    for key in (groups,source):
        _,p,n=np.unique(key,return_counts=True,return_inverse=True)
        weights*=n[p.ravel()]**(-.4)
    weights/=weights.mean()
    count=(mask.T*weights)@mask
    def gram(matrix,adjust):
        if adjust:
            avg=matrix.sum(1)/mask.sum(1).clip(1)
            matrix=matrix-avg[:,None]*mask
        mu=weights@matrix/(weights@mask+1.e-6)
        z=(matrix-mu*mask)*np.sqrt(weights[:,None])
        z=z/np.sqrt((z*z).sum(0,keepdims=True)+1.e-6)
        return z.T@z
    def partial(K,strength):
        prec=np.linalg.solve(K+strength*I,I)
        return I-prec/np.diag(prec)[None,:]
    C=.63*gram(level,True)+.37*gram(hot,True)
    raw=.63*gram(level,False)+.37*gram(hot,False)
    shape=u.graph(reg,'aligned').astype('d')
    assert C.shape==raw.shape==shape.shape==(SIZE,SIZE)
    net={}
    def put(key,x):
        buf=x.copy()
        np.fill_diagonal(buf,0.)
        net[key]=buf
    put('precision',partial(C,.38))
    put('tight',partial(C,.09))
    put('residual',C)
    put('unadjusted',raw)
    put('observed',gram(mask.astype('d'),True))
    put('mask',count/np.sqrt((np.diag(count)[:,None]+1.)*(np.diag(count)[None,:]+1.)))
    put('receptor',np.maximum(0.,shape)**4)
    put('coupled',partial(C+.55*shape@shape.T/SIZE,.38))
    # Conditional shared hits in co-tested rows. Smooth rare pairs.
    support=(hot.T*weights)@mask
    successes=(hot.T*weights)@hot
    background=(weights@hot+.5)/(weights@mask+5.)
    rate=(successes+6.*background[None,:])/(support+6.)
    put('lift',np.log(rate.clip(1.e-5)/background[None,:]))
    j=np.random.default_rng(7110).permutation(SIZE)
    put('permuted',net['precision'][np.ix_(j,j)])
    assert all(np.isfinite(v).all() and not np.diag(v).any()for v in net.values())
    return net


def one(fold,x,base):
    # This calculation needs only the six folds, training measurements and domain views.
    path=u.b.FILES/'surface.npz'
    assert sha(path)==u.SCREEN
    with np.load(path,allow_pickle=False) as archive:
        tr=archive['training_'+fold]
        te=archive['held_'+fold]
        group=archive['group'][:u.b.N]
        study=archive['study'][:u.b.N]
        assert min(tr.min(),te.min())>=0 and max(tr.max(),te.max())<u.b.N
        assert not np.intersect1d(study[tr],study[te]).size
        assert not np.intersect1d(group[tr],group[te]).size
        reg=u.Box(**{n:archive[n] for n in u.REGION})
        d=u.Box(te=te,source=study[tr],group=group[tr],reg=reg,y=archive['y'][tr].astype('f'))
    log('LOADED',fold,len(tr),len(te))
    z=x[d.te].astype('d')
    graph=graphs(d.y,d.reg,d.source,d.group)
    other=norm(base['pool_light'][d.te])
    primary=norm(z)
    rank=np.argsort(np.argsort(-z,axis=1,kind='stable'),axis=1,kind='stable')
    # All 424 addresses remain present. Unknown pharmacology never creates
    # a negative label. Clamp the contribution of an isolated maximum.
    w=softmax(.8*primary+.35*other,axis=1)
    cap=np.minimum(w,.1)
    prior=cap/cap.sum(1,keepdims=True)
    sharp=softmax(1.55*primary,axis=1)
    top=(rank<4).astype('d')/4.
    out={}
    for name,M in graph.items():
        for code,signal in [('soft',prior),('concentrated',sharp),('top',top)]:
            # No protein can be its own source. Divide by remaining mass.
            v=norm((signal@M)/(1.-signal).clip(.08))
            for strength in (.05,.12,.28):
                key=f'{name}_{code}_{round(100*strength)}'
                out[key]=(z+strength*v).astype('f')
            if code=='soft':
                for q,k in [('protect',.22),('joint',.4)]:
                    gain=v*.20
                    if q=='protect':
                        gain=np.where(rank<2,0.,gain)
                        guess=z+gain
                        floor=np.partition(z,-2,axis=1)[:,-2:-1]
                        guess=np.where(rank>=2,np.minimum(guess,floor-.0001),z)
                        assert np.array_equal(guess.argmax(1),z.argmax(1))
                    else:
                        # The same scoring map applied to the earlier library score.
                        guess=a.std(base['pool_joint'][d.te])+k*gain
                    out[f'{name}_{q}']=guess.astype('f')
    return d.te,out,graph,dict(ntrain=len(d.y),nheld=len(d.te),group_count=len(np.unique(d.group)),
                 active=int((d.y>65.).sum()),measured=int(np.isfinite(d.y).sum()))


def run(name):
    folder=u.OUTPUT/name
    folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'issued.json').exists()
    log('COLLECT')
    x,base,source=prior()
    log('PRIOR',x.shape)
    whole={'tournament':x,'prior_pool':base['pool_joint']}
    seen=np.zeros(len(x),int);locks={}
    for f in u.b.FOLDS:
        log('START',f)
        idx,values,graphs,counts=one(f,x,base)
        seen[idx]+=1
        paths=save(u.MODEL/name/(f+'.npz'),**graphs)
        locks[f]=dict(matrices=paths,**counts)
        for k,v in values.items():
            if k not in whole:whole[k]=np.full(x.shape,np.nan,'f')
            whole[k][idx]=v
        log('FOLD',f,counts,len(values))
    assert (seen==1).all() and FIRST in whole
    assert all(z.shape==(947,SIZE)and np.isfinite(z).all()for z in whole.values())
    seal=save(folder/'conditional.npz',**whole)
    signature=dict(primary=FIRST,code=sha(__file__),earlier=PREV,design=sha(PLAN),forecasts=seal,
        held_measurements_before_issue=False,screen=u.SCREEN,nested=u.NESTED,inputs=source,folds=locks)
    note(folder/'locked.json',signature)
    # The study outcomes and competitor controls appear only after locking.
    ref=a.references()
    cases=[(FIRST,b) for b in ['tournament','ppb3_mean','ppb4_max','permuted_soft_12','residual_soft_12','mask_soft_12']]
    pairs=a.evaluate(folder,whole,ref,signature,cases)
    import csv
    with (folder/'scores.tsv').open() as fit:
        rows=list(csv.DictReader(fit,delimiter='\t'))
    k,=[r for r in rows if r['study']=='pkis1'and r['method']=='tournament']
    assert abs(float(k['map10'])-.411946451915577)<1.e-8
    note(folder/'verified.json',dict(summary=sha(folder/'summary.json'),prior=k['map10'],
         orders=seal,complete=True,production=False))


if __name__=='__main__':
    assert __debug__
    with threadpool_limits(2,user_api='blas'):run(sys.argv[1])
