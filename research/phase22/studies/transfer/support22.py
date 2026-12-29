"""Can independent receptor nominations support each other on the reviewed axis?

Development-only. Stage one fixes annual chemical profile graphs using
frozen responses to historical donors. Stage two transports unlabelled
nominations and tests independent biological agreement on candidate-specific
donors. No observation, study id, frequency of measured outcomes, family of
a measured response or held label can enter either stage.
"""
from pathlib import Path
import numpy as np
import os,sys,hashlib,time,json
from scipy.sparse import csr_matrix
from scipy.special import expit
from threadpoolctl import threadpool_limits
from risk22 import ROOT,SCR,original,molecule,sha,receipt,read,save,THREADS,log
from combination22 import base_orders,KNOWN
from compare22 import historical,header,SET,pin,arr
from bg_read22 import MODES,packet,LABELS

INVENTORY='4c84319a3b0349f01676660b7d27c7013b59624ae65ceb1446e339e28262a587'
DEPTH=32
WIDTH=20429
SEED=291216
CHUNK=64
def stamp(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def graph(matrix,yr):
    n=len(matrix);rng=np.random.default_rng(SEED+yr)
    V=np.asarray(matrix,'f')
    V/=np.linalg.norm(V,axis=1,keepdims=True).clip(.001)
    # A stratified small-library sensitivity and the same-year random control.
    group=rng.permutation(n)//96
    groups={j:np.flatnonzero(group==j)for j in np.unique(group)}
    if len(groups[max(groups)])<16:
        group[group==max(groups)]=max(groups)-1
    nbr=np.empty((n,3,12),'i4')
    val=np.empty_like(nbr,dtype='f')
    for a in range(0,n,384):
        ii=np.arange(a,min(n,a+384));m=np.arange(len(ii))
        c=V[ii]@V.T
        c[m,ii]=-np.inf
        for g in range(3):
            if g==0:rank=c
            elif g==1:rank=np.where(group[ii,None]==group[None,:],c,-np.inf)
            else:
                rank=rng.random(c.shape,dtype='f')
                rank[m,ii]=-np.inf
            ix=np.argpartition(-rank,11,axis=1)[:,:12]
            assert np.isfinite(np.take_along_axis(rank,ix,1)).all()
            dist=np.take_along_axis(c,ix,1)
            key=np.argsort(-dist,axis=1,kind='stable')
            nbr[ii,g]=np.take_along_axis(ix,key,1)
            val[ii,g]=np.take_along_axis(dist,key,1)
        if not a%3840:log('GRAPH',yr,a,n)
    assert not (nbr==np.arange(n)[:,None,None]).any()
    assert np.isfinite(val).all()
    return nbr,val
def roster(h):
    m=pin(ROOT/'effectsA/issued.json',INVENTORY)
    old,_,_=base_orders(h)
    assert m['known']==KNOWN and m['prior']==SET
    modern={}
    for key in MODES:
        orders,price,signature=packet('priorA',h,key)[1]
        assert m['inputs'][key]==signature
        for label in ['normalised','excess','consensus','fit']:
            modern[key,label]=orders[:,LABELS.index(label)].copy()
    path=ROOT/'effectsA/lists/duet_normalised.npz'
    match=read(path,m['blends']['duet_normalised'])
    assert match.half.shape==(len(h.row),32)
    return {'prior':old['pseudo'],'duet':match.half,'registration':modern['partial','consensus'],
        'active':modern['conditional','normalised'],'coverage':modern['coverage','normalised'],
        'excess':modern['coverage','excess'],'all':modern['complete','normalised'],
        'static':modern['static','normalised'],'regional':modern['regional','normalised'],
        'sequence':modern['sequence','normalised'],'control':modern['control','normalised'],
        'rewired':modern['rewired','normalised'],'price':modern['partial','fit']}
def votes(ids):
    x=ids.astype('i4')
    return csr_matrix((np.tile(6./(6.+np.arange(x.shape[1],dtype='f')),len(x)),
                 x.ravel(),np.arange(0,x.size+1,x.shape[1])),shape=(len(x),WIDTH))
def transfer(idx,val,constant=False):
    w=np.ones_like(val)if constant else np.exp(7.*(val-val.max(1,keepdims=True)))
    w/=w.sum(1,keepdims=True)
    return csr_matrix((w.ravel(),idx.ravel(),np.arange(0,idx.size+1,idx.shape[1])),shape=(len(idx),len(idx)))
def reduce(ids):
    # Left-justified union, ascending target IDs. Multiple sources make
    # one summed vote. The -1 slots are never used for output.
    ordered=np.sort(ids,axis=1)
    ok=np.ones(ordered.shape,bool)
    ok[:,1:]=ordered[:,1:]!=ordered[:,:-1]
    size=ok.sum(1)
    q,t=np.nonzero(ok)
    u=ordered[q,t]
    index=np.zeros((len(ids),size.max()),'i4')
    r=np.arange(len(t))-(size.cumsum()-size)[q]
    index[q,r]=u
    return index,q,r,u
def standard(x):return x/np.maximum(.01,x.max(1,keepdims=True))

def evaluate_window(y,h,sub,rosters):
    source=original(y,-1)
    assert np.array_equal(source.row,h.row[sub])
    n=len(source.row)
    idmap=np.full(WIDTH,-1,'i4')
    idmap[source.risk]=np.arange(len(source.risk))
    donor=molecule(source,False)
    assert donor.shape[:2]==(n,len(source.source))
    # Approximate profile similarity from a common label-free projection.
    strength=.55*donor[:,:,2]+.30*donor[:,:,1]+.15*donor[:,:,3]
    rng=np.random.default_rng(SEED)
    projection=rng.standard_normal((len(source.source),192),dtype='f')/np.sqrt(192.)
    matrix=strength@projection
    nbr,val=graph(matrix,y)
    ids={k:v[sub]for k,v in rosters.items()}
    assert all(np.all(idmap[v]>=0)for v in ids.values())
    V={k:votes(x)for k,x in ids.items()}
    ensemble=V['duet']*.45+V['prior']*.12+V['active']*.15+V['coverage']*.10+V['registration']*.12+V['regional']*.06
    prob=np.asarray(ensemble.mean(0)).ravel()
    peer={}
    for i,name in enumerate(['year','batch','uniform']):
        W=transfer(nbr[:,i],val[:,i],constant=(i==2))
        peer[name]=W@ensemble
    out={};signals={}
    for offset in range(0,n,CHUNK):
        b=slice(offset,min(n,offset+CHUNK))
        candidate,q,r,t=reduce(np.column_stack([a[b]for a in ids.values()]))
        ok=np.zeros_like(candidate,bool);ok[q,r]=True
        assert (idmap[t]>=0).all()
        axes=idmap[t]
        # Vectorised evidence for the same candidate on eight related paths.
        m=source.mass[axes].astype('f')
        e=source.index[axes]
        support=strength[q[:,None,None]+offset,e]
        block=(support*m).sum(2)/(m.sum(2)+.06)
        concentration=(np.maximum(support,0.)*m).max(2)
        direct=.74*block+.26*concentration
        def scatter(x):
            a=np.zeros_like(candidate,dtype='f')
            a[q,r]=x
            return a
        def sample(m):return scatter(np.asarray(m[b][q,t]).ravel())
        base=sample(ensemble)
        values={k:sample(u)for k,u in V.items()}
        conventional=values['duet']
        penalty=.45*values['static']+.55*values['rewired']
        core=direct[:,:7]
        # Confirmations from distinct connected donor identities and routes.
        primary=np.sort(core,axis=1)[:,-3:]
        confirm=scatter(expit(.72*(primary.mean(1)-1.1)))
        high=scatter(expit(.70*(direct[:,:3].max(1)-1.8)))
        regional=scatter(expit(.65*(direct[:,4:7].max(1)-1.7)))
        place=scatter(expit(.65*(direct[:,7]-1.7)))
        delta=regional-place
        scarcity=scatter(np.power(.02+prob[t],-.26))
        rarity=standard((.03*ok+base)*scarcity)
        gain=np.maximum(base-.28*penalty,0.)
        biology=.55*confirm+.20*high+.25*regional
        control=.55*confirm+.20*high+.25*place
        attention=values['registration']+.35*values['price']
        ranks={'duet':conventional,'prior':values['prior'],'mixture':base,'concentrated':rarity,
            'conditional':.45*base+.55*values['active'],'consensus':.35*base+.65*values['registration'],
            'registration':values['registration'],'profile':.42*base+.58*biology,
            'enrichment':.70*rarity+.30*biology,'robust':.60*gain+.40*biology,
            'cavity':base+.28*delta,'control':.42*base+.58*control,'availability':.42*base+.58*high,
            'local':.30*base+.70*regional,'signed':.48*base+.24*attention+.28*biology,
            'sparse':values['excess']*.47+.32*base+.21*biology,
            'positive':.36*base+.40*attention+.24*high,
            'agreement':gain+.44*confirm-.16*values['control']}
        for name,v in peer.items():
            context=sample(v);expected=scatter(prob[t])
            above=standard(np.maximum(context-expected,0.)*scarcity)
            consistency=standard(np.sqrt(np.maximum(base*above,0.)))
            ranks[name+'_mean']=.54*base+.46*context
            ranks[name+'_lift']=.44*base+.38*above+.18*biology
            ranks[name+'_mediation']=.47*gain+.29*confirm+.24*consistency
            ranks[name+'_guard']=.66*conventional+.20*above+.14*biology
            ranks[name+'_tail']=.25*values['registration']+.25*attention+.25*high+.25*above
        for name,score in ranks.items():
            assert np.isfinite(score).all()
            score=np.where(ok,score,-np.inf)
            top=np.argsort(-score,axis=1,kind='stable')[:,:32]
            assert np.isfinite(np.take_along_axis(score,top,1)).all()
            got=np.take_along_axis(candidate,top,1)
            out.setdefault(name,np.empty((n,32),'i2'))[b]=got
            def first(v):return np.take_along_axis(v,top[:,:1],1).ravel()
            signals.setdefault(name,np.empty((n,10),'f'))[b]=np.column_stack(
                [first(p)for p in (base,penalty,high,regional,place,confirm,attention,conventional,rarity,biology)])
        if not offset%4096:log('NOMINATED',y,offset,n)
    for mode in ['duet','prior','registration']:np.testing.assert_array_equal(ids[mode],out[mode])
    for ids in out.values():
        assert np.all(idmap[ids]>=0)and (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    return out,signals,dict(year=y,rows=n,source=source.stamp,graph=stamp(nbr),values=stamp(val),
        projection=stamp(projection),mean=[float(k)for k in val.mean((0,2))])
def run(out):
    dest=ROOT/out;dest.mkdir(exist_ok=True,parents=True)
    h=historical()
    rosters=roster(h)
    cfg=dict(annual=SET,inputs=INVENTORY,source=sha(Path(__file__)),identity=stamp(h.row),
             proposals={k:stamp(v)for k,v in rosters.items()},seed=SEED,masks=False)
    cards={}
    for y in (2021,2022,2023):
        sub=np.flatnonzero(h.year==y)
        f=dest/(str(y)+'.npz');p=f.with_suffix('.json')
        if p.is_file():
            code=json.loads(p.read_bytes())
            assert code['cfg']==cfg and code['digest']==sha(f)
            cards[str(y)]=sha(p)
            continue
        with threadpool_limits(limits=max(1,THREADS),user_api='blas'):
            orders,signals,meta=evaluate_window(y,h,sub,rosters)
        names=list(orders)
        key=save(f,True,row=h.row[sub],names=np.asarray(names),orders=np.stack([orders[n]for n in names],axis=1),
                    signals=np.stack([signals[n]for n in names],axis=1))
        cards[str(y)]=receipt(p,dict(cfg=cfg,summary=meta,digest=key,policies=names))
        log('SIGNED',y,cards[str(y)])
    log('ISSUED',receipt(dest/'issued.json',dict(cfg=cfg,years=cards,held_outcomes=False)))
if __name__=='__main__':run(*sys.argv[1:])
