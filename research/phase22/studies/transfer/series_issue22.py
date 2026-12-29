"""Adaptive molecular series and finite receptor capacity without target outcomes."""
from pathlib import Path
import os,sys,time
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
from scipy.sparse import csr_matrix,diags
import series_graph22 as graph
from series_graph22 import PLAN,LIB,K,ROOT,THREADS,sha,read,pin,receipt,save,log,stamp,historical,SET
from support22 import WIDTH,INVENTORY,roster,votes
from support_read22 import nominations
from pulse_read22 import OLD,PIN
YEAR=0
def transitions(g):
    n=len(g.owner)
    def weighted(j,kind=0):
        idx=g.nbr[:,j];s=g.sim[:,j]
        if kind==1:idx=g.reshuffle;s=s[np.argsort(g.move)]
        assert not (g.owner[idx]==g.owner[:,None]).any()
        p=np.exp((12. if j==1 else 17.)*(s-s.max(1,keepdims=True)))
        p/=p.sum(1,keepdims=True)
        return csr_matrix((p.ravel(),idx.ravel(),np.arange(0,n*K+1,K)),shape=(n,n))
    def normalize(u):
        v=u.tocsr();size=np.asarray(v.sum(1)).ravel()
        assert size.min()>0
        return (diags(1./size)@v).astype('f')
    a=weighted(0)
    yield 'exact',a
    yield 'moved',weighted(0,1)
    yield 'small',weighted(2)
    yield 'first',weighted(1)
    # Upweight mutual contacts, while preserving directed neighbourhoods for sparse classes.
    b=a.multiply(a.T).sqrt()
    yield 'mutual',normalize(.13*a+b)
    c=(a@a).tocoo()
    c.data[g.owner[c.row]==g.owner[c.col]]=0
    c.eliminate_zeros()
    # Restrict two-step evidence to the strongest 32 neighbours.
    c=c.tocsr()
    for j in range(n):
        z=c.data[c.indptr[j]:c.indptr[j+1]]
        if len(z)>K:z[np.argsort(-z,kind='stable')[K:]]=0.
    c.eliminate_zeros()
    yield 'twostep',normalize(.30*a+c)
def pulse(year,rows):
    s=ROOT/'pulseA'/f'{year}.json'
    rec=pin(s,sha(s))
    assert rec['cfg']['version']==PIN and not rec['cfg']['labels']
    z=read(s.with_suffix('.npz'),rec['packet'])
    np.testing.assert_array_equal(rows,z.row)
    return {k:z.orders[:,i] for i,k in enumerate(z.names)},sha(s)
def matrix(bags):
    m=None
    for item,wt in bags:
        z=votes(item)*np.float32(wt)
        m=z if m is None else m+z
    return m.tocsr()
def unit(x):
    return x/np.maximum(np.float32(.02),x.max(1,keepdims=True))
def balanced(ids,weight,prior):
    # A soft capacity constraint. The total budget tracks the supplied library.
    # Use only the supported (nonzero) edges of the sparse bipartite graph.
    w=np.maximum(weight,0.)
    cap=(prior+.00012)**.68
    valid=np.zeros_like(cap,bool);valid[np.unique(ids)]=True
    cap[~valid]=0;cap=cap*len(ids)/cap.sum()
    raw=np.exp(np.clip(8.*(w-w.max(1,keepdims=True)),-40,0))*(w>0)
    value=np.ones(WIDTH,'f')
    for _ in range(12):
        mass=raw*value[ids]
        mass/=mass.sum(1,keepdims=True).clip(1.e-9)
        demand=np.bincount(ids.ravel(),weights=mass.ravel(),minlength=WIDTH)
        value=np.power((cap+.05)/(demand+.05),.37).astype('f')
    return unit(raw*value[ids])
def local_candidates(msg,annual,base,rarity,prop,lo):
    n=msg.shape[0];sel=slice(lo,lo+n)
    a=annual[sel].toarray();b=base[sel].toarray()
    raw=msg.toarray()
    plus=np.maximum(raw-prop[None,:],0.)*rarity
    core=.35*a+.35*b+.17*unit(raw)+.13*unit(plus)
    # Include high annual, high own and peer-only proposals. In ties sort by address.
    threshold=np.partition(core,-96,axis=1)[:,-96:-95]
    ids=np.flatnonzero(np.maximum(0,(core>=threshold).sum(1)-96))
    y=np.argpartition(-core,95,axis=1)[:,:96]
    if len(ids):y[ids]=np.argsort(-core[ids],axis=1,kind='stable')[:,:96]
    y.sort(1)
    def sub(z):return np.take_along_axis(z,y,1)
    return y.astype('i2'),np.stack([sub(z)for z in [a,b,raw,unit(plus)]],axis=2)
def serve(block,table,annual,base,fun,control,prop,rare):
    name,w=block
    assert np.isfinite(w.data).all()and w.nnz>0 and not w.diagonal().any()
    np.testing.assert_allclose(np.asarray(w.sum(1)).ravel(),1.,atol=3.e-6)
    n=w.shape[0];kinds=[]
    for start in range(0,n,128):
        kinds.append(local_candidates(w[start:start+128]@table,annual,base,rare,prop,start))
    ids=np.concatenate([x[0]for x in kinds]);scores=np.concatenate([x[1]for x in kinds])
    a,b,c,d=scores.transpose(2,0,1)
    i=np.arange(n)[:,None]
    def addressed(x):
        # SciPy may return a sparse matrix for two-dimensional index arrays.
        j=np.broadcast_to(i,ids.shape).ravel()
        picked=x[j,ids.ravel()]
        if hasattr(picked,'toarray'):picked=picked.toarray()
        out=np.asarray(picked,dtype='f').reshape(ids.shape)
        assert type(out) is np.ndarray and np.isfinite(out).all()
        return out
    h=addressed(fun);g=addressed(control)
    valid=(a+b+c)>0
    assert (valid.sum(1)>=32).all()
    both=np.sqrt(c*b)
    # Estimate receptor specificity conditional on restricting the molecular library.
    mean=prop[ids]
    likelihood=np.log((.025+c)/(.025+mean))
    normalized=unit(np.maximum(likelihood,0.))
    exposed=unit(np.maximum(c-.35*g,0.)*rare[ids])
    core=.39*b+.38*d+.23*both
    mixed=.44*a+.56*core
    pressure=balanced(ids,mixed,prop)
    modes={'message':.37*b+.63*c,'excess':core,'annual':mixed,
           'corrected':.57*a+.25*normalized+.18*unit(both),'tail':.44*a+.36*exposed+.20*h,
           'balanced':.56*mixed+.44*pressure,
           'niches':.44*b+.34*pressure+.22*exposed,
           'receptor':.45*a+.29*normalized+.26*h,
           'convergence':.26*a+.26*b+.18*h+.30*unit(np.sqrt(h*c))}
    out={};signals={}
    for label,v in modes.items():
        name1=name+'_'+label
        v=np.where(valid,v,-1.e4)
        top=np.argsort(-v,axis=1,kind='stable')[:,:32]
        assert np.take_along_axis(valid,top,1).all()
        pred=np.take_along_axis(ids,top,1)
        best=np.take_along_axis(v,top,1)
        def pick(u):return u[i[:,0],top[:,0]]
        out[name1]=pred
        signals[name1]=np.stack((best[:,0],best[:,0]-best[:,1],best[:,0]-best[:,9],
                                 pick(mean),pick(c),pick(d),pick(h),pick(g),pick(b)),axis=1).astype('f')
    log('PROPAGATED',YEAR,name,w.nnz)
    return out,signals
def run(graphs,series,year):
    global YEAR
    YEAR=year
    start=time.monotonic()
    path=ROOT/series/f'{year}.json'
    original=ROOT/graphs/f'{year}.json'
    pin0=sha(original);r=pin(original,pin0)
    assert r['plan']['source']==sha(graph.__file__) and r['plan']['program']==sha(LIB)
    assert not r['plan']['labels'] and r['plan']['year']==year
    g=read(original.with_suffix('.npz'),r['graph'])
    h=historical();here=h.year==year;rows=h.row[here]
    np.testing.assert_array_equal(rows,g.row)
    pulse_orders,signature=pulse(year,rows)
    plan=dict(graph=pin0,annual=OLD,prior=INVENTORY,pulse=signature,history=SET,
              workers=sha(__file__),study=sha(PLAN),year=year,labels=False)
    if path.exists():
        ready=pin(path,sha(path))
        assert ready['plan']==plan and ready['output']==sha(path.with_suffix('.npz'))
        return
    name,forecast,_,old=nominations('mediatedA',h)
    assert old==OLD
    annual_ids=forecast[here,name.index('year_lift')]
    del forecast
    values={k:v[here]for k,v in roster(h).items()}
    annual=votes(annual_ids)
    base=matrix([(values[k],w) for k,w in [('duet',.45),('prior',.12),('active',.15),
           ('coverage',.10),('registration',.12),('regional',.06)]])
    fun=matrix([(pulse_orders[k],w)for k,w in [('function_inverse',.50),('region_inverse',.25),('full_inverse',.25)]])
    control=matrix([(values['static'],.40),(values['rewired'],.35),(pulse_orders['donor_inverse'],.25)])
    prop=np.asarray(base.mean(0)).ravel()
    rarity=(.01+prop)**(-.32)
    out={'annual':annual_ids,'duet':values['duet']};signals={}
    fixed=lambda block:serve(block,base,annual,base,fun,control,prop,rarity)
    with ThreadPoolExecutor(max_workers=min(3,THREADS))as pool:
        for a,b in pool.map(fixed,transitions(g)):
            out.update(a);signals.update(b)
    for tag in ('annual','duet'):
        s=np.zeros((len(rows),9),'f')
        s[:,0]=1.;s[:,3]=prop[out[tag][:,0]]
        signals[tag]=s
    keys=list(out)
    pack=np.stack([out[n] for n in keys],1)
    side=np.stack([signals[n] for n in keys],1)
    assert np.isfinite(side).all()and np.isin(pack,h.dated[year-2021]['risk']).all()
    assert np.all(np.diff(np.sort(pack,axis=2),axis=2)>0)
    a=save(path.with_suffix('.npz'),True,row=rows,names=keys,ids=pack,signals=side)
    stamp=receipt(path,dict(plan=plan,output=a,job=os.environ['PBS_JOBID'],release=os.environ['REL'],
                        n=len(rows),methods=len(keys),seconds=time.monotonic()-start))
    log('PROPAGATION-SEALED',year,stamp)
if __name__=='__main__':
    with threadpool_limits(1):run(sys.argv[1],sys.argv[2],2020+int(sys.argv[3]))
