"""Adjust new-receptor nominations for how often each receptor is proposed.

Every proposed receptor has a rank among all receivers in that year's risk
set. For calibration measure how often it was proposed at least as high in
the previous, fully masked 2020 forecast. Observed response signs in 2020
are fitted only after constructing rank and frequency features. All
2021–2023 outcomes remain in a separate reader.
"""
import os,sys,json,time
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from risk22 import ROOT,THREADS,HISTORY,sha,save,receipt,log
from combination22 import NAMES,ISSUE,historic_signs,fetch
WIDTH=20429
DEPTH=128
COUNT=5
BLOCK=192
LABELS=['consensus','rarity','normalised','excess','evidence','specific','fit','profit']
def background(ids):
    # The null preserves the position of routine receptors and target
    # annotation. Never use the frequency of these later query forecasts.
    hist=np.zeros((COUNT,WIDTH,DEPTH),'i4')
    for k in range(COUNT):
        addr=ids[:,k].astype('i4')*DEPTH+np.arange(DEPTH,dtype='i4')
        hist[k]=np.bincount(addr.ravel(),minlength=WIDTH*DEPTH).reshape(WIDTH,DEPTH)
    return hist.cumsum(2,dtype='i4')
def features(v,begin,bg,n0,training):
    ids=v.ids[begin:begin+BLOCK]
    n,m,k=ids.shape
    assert k==DEPTH and m==COUNT
    indices=ids.reshape(n,-1).astype('i4')+WIDTH*np.arange(n,dtype='i4')[:,None]
    # Stable sorting gives one candidate per unique (query, receptor).
    flat=indices.ravel()
    perm=np.argsort(flat,kind='stable')
    ordered=flat[perm]
    change=np.r_[True,np.diff(ordered)!=0]
    group=change.cumsum(dtype='i4')-1
    inverse=np.empty_like(group);inverse[perm]=group
    q,t=np.divmod(ordered[change],WIDTH)
    index=inverse.reshape(ids.shape)
    shape=(len(q),m)
    row=np.empty((len(q),m),'f')
    row.fill(0.)
    rate=np.zeros_like(row)
    global_rate=bg[:,t,-1].T.astype('f')
    peak=np.zeros_like(row)
    rr=np.arange(k,dtype='i4')
    discount=1./(1.+rr/12.)
    for h in range(m):
        count=bg[h,ids[:,h],rr]-int(training)
        assert count.min()>=0
        qix=index[:,h]
        row[qix,h]=discount
        rate[qix,h]=(count+.5)/(n0-int(training)+1.)
        peak[qix,h]=1./(1.+rr/2.)
    active=row>0
    global_rate=(global_rate-int(training)*active)/float(n0-int(training))
    assert global_rate.min()>=0.
    votes=active.mean(1,dtype='f')
    rarity=-np.log10(.001+np.clip(rate,0.,1.))
    discount0=1./(1.+rate*20.)
    # Several deterministic orderings provide controls for seeing only a
    # few high-frequency proteins. The empirical null uses leave-one-out
    # frequencies for training observations.
    raw=np.mean(row**.75,1)
    w=row**.80
    weighted=(w*np.sqrt(discount0)).mean(1)
    calibrated=(w*discount0).mean(1)
    excess=(w/(1.+global_rate*6.)).mean(1)
    evidence=(row**.35*rarity).mean(1)
    joint=(row[:,1]**.35*row[:,3]**.25+.25*row[:,3]**.65)*np.sqrt(discount0[:,1])
    strength=(w*rarity).max(1)
    nearest=peak.max(1)
    mean_support=global_rate.mean(1)
    columns=[votes,raw,weighted,calibrated,excess,evidence,joint,nearest,strength,
             row.max(1),row.min(1),peak.mean(1),mean_support,np.sqrt(mean_support),
             ((1.-rate)*active).mean(1),peak[:,3]]
    columns.extend(row.T)
    columns.extend((row*np.sqrt(discount0)).T)
    columns.extend((row*global_rate).T)
    X=np.ascontiguousarray(np.column_stack(columns),dtype='f')
    assert X.shape==(len(q),31)and np.isfinite(X).all()
    # Use a common full-ranking deterministic base for exact tail ties.
    rank=np.column_stack([raw,weighted,calibrated,excess,evidence,joint+.10*calibrated])
    return q,t,X,rank

def calibrate(x,y,wts,rate):
    # Logistic occurrence of a recorded active or weak observation in the
    # calendar. No missing interaction is labelled as measured inactivity.
    def obj(t):
        z=x@t[:-1]+t[-1]
        r=wts*(expit(z)-y)
        value=wts@(np.logaddexp(0.,z)-y*z)+rate*.5*(t[:-1]@t[:-1])
        return value,np.r_[x.T@r+rate*t[:-1],r.sum()]
    start=np.zeros(x.shape[1]+1)
    start[-1]=np.log((wts@y+.5)/(wts@(1.-y)+.5))
    v0=obj(start)[0]
    opt=minimize(obj,start,jac=True,method='L-BFGS-B',options=dict(maxiter=130,maxcor=11,ftol=1.e-9))
    assert np.isfinite(opt.x).all()and opt.fun<=v0+1.e-6
    return dict(beta=opt.x.tolist(),init=float(v0),loss=float(opt.fun),nit=int(opt.nit),mass=float(wts@y))
def fit(v,bg,labels):
    event=labels.row.astype('i8')*WIDTH+labels.target
    np.testing.assert_array_equal(np.sort(v.row),np.unique(labels.row))
    yes=event[labels.active.astype(bool)];no=event[labels.weak.astype(bool)]
    rng=np.random.default_rng(351459)
    examples=[];a=[];b=[];w=[];total=0
    for begin in range(0,len(v.row),BLOCK):
        q,t,x,r=features(v,begin,bg,len(v.row),True)
        coords=v.row[begin+q].astype('i8')*WIDTH+t
        ay=np.isin(coords,yes)
        by=np.isin(coords,no)
        assert not (ay&by).any()
        # Keep all signed observations, a uniform sample of unreported
        # combinations and importance weights for the resulting imbalance.
        use=ay|by|(rng.random(len(q))<1./16.)
        total+=len(q)
        examples.append(x[use]);a.append(ay[use]);b.append(by[use]);w.append(np.where((ay|by)[use],1.,16.))
    x=np.concatenate(examples).astype('d')
    weights=np.concatenate(w)
    u=np.average(x,axis=0,weights=weights)
    sd=np.sqrt(np.average((x-u)**2,axis=0,weights=weights)).clip(.10)
    x=np.clip((x-u)/sd,-6,7)
    fields=dict(avg=u.tolist(),scale=sd.tolist(),rows=len(v.row),proposed=total,selected=len(weights))
    for name,observation in [('active',a),('weak',b)]:
        targets=np.concatenate(observation).astype('d')
        fields[name]=calibrate(x,targets,weights,42.)
    return fields

def reprice(v,bg,n0,model):
    depth=np.empty((len(v.row),len(LABELS),32),'i2')
    price=np.empty((len(v.row),len(LABELS),2),'f')
    truth=np.array(model['avg']);scale=np.array(model['scale'])
    coef=np.column_stack([model[k]['beta']for k in ['active','weak']])
    for start in range(0,len(v.row),BLOCK):
        q,t,x,raw=features(v,start,bg,n0,False)
        n=int(q.max())+1
        normal=np.clip((x-truth)/scale,-6,7)
        odds=expit(normal@coef[:-1]+coef[-1])
        gain=odds[:,0]-.35*odds[:,1]
        scores=np.column_stack([raw,odds[:,0],gain])
        assert np.isfinite(scores).all()
        # Pad to the largest union size in the block, then order every
        # unique receptor by score and by its stable catalogue address.
        counts=np.bincount(q)
        assert counts.min()>=128
        loc=np.arange(len(q))-(counts.cumsum()-counts)[q]
        lookup=np.zeros((n,counts.max()),'i4')
        lookup[q,loc]=np.arange(len(q))
        buf=np.full(lookup.shape,-np.inf)
        for h in range(scores.shape[1]):
            buf[q,loc]=scores[:,h]
            # Stable full ordering handles ties inside each ligand.
            idx=np.argsort(-buf,axis=1,kind='stable')[:,:32]
            latest=np.take_along_axis(lookup,idx,axis=1)
            depth[start:start+n,h]=t[latest]
            price[start:start+n,h]=odds[latest[:,0]]
    assert (np.diff(np.sort(depth,axis=2),axis=2)>0).all()
    assert np.isin(depth,v.risks).all()and np.isfinite(price).all()
    return depth,price

def fit_and_issue(axis,output,programs):
    name=programs.split(',')[int(os.environ['SLOT'])-1]
    t=time.monotonic()
    out=ROOT/output/name
    out.mkdir(exist_ok=True,parents=True)
    src=sha(__file__)
    base,sig=fetch(axis,name,2020)
    n0=len(base.row)
    bg=background(base.ids)
    card=out/'prior.json'
    controls=dict(code=src,axis=sig,policy=name,history=HISTORY,source=ISSUE,seed=351459,recipes=LABELS)
    if card.exists():
        values=json.loads(card.read_bytes())
        assert values['cfg']==controls
        model=values['model']
    else:
        with threadpool_limits(limits=THREADS):model=fit(base,bg,historic_signs())
        receipt(card,dict(cfg=controls,model=model))
    log('CALIBRATED',name,model['proposed'],model['active']['mass'],model['weak']['mass'])
    del base
    sealed={}
    with threadpool_limits(limits=1):
        for year in (2021,2022,2023):
            path=out/(str(year)+'.npz')
            seal=path.with_suffix('.json')
            if seal.exists():
                doc=json.loads(seal.read_bytes())
                assert doc['cfg']==controls and doc['prior']==sha(card)and doc['forecasts']==sha(path)
            else:
                v,d=fetch(axis,name,year)
                assert d==sig
                ids,tariffs=reprice(v,bg,n0,model)
                digest=save(path,True,row=v.row,order=ids,price=tariffs,labels=np.array(LABELS))
                receipt(seal,dict(cfg=controls,prior=sha(card),year=year,n=len(v.row),forecasts=digest))
            sealed[str(year)]=sha(seal)
            log('FORECASTS',name,year,sealed[str(year)],round(time.monotonic()-t,2))
    log('ISSUED',name,receipt(out/'issued.json',dict(cfg=controls,calibrators=sha(card),
                  years=sealed,used_later_outcomes=False)))
if __name__=='__main__':fit_and_issue(*sys.argv[1:])
