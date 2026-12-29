"""Resolve a discovery contrast against repeated source-only sign permutations.

Keep projections, sample edges, singular rank, degrees and target allocations fixed.
The global permutation moves signs freely. Within-drug and within-protein controls
preserve the response rates of the respective auxiliary axis exactly.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,time,multiprocessing as mp
import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
from scipy.special import softmax
from readthrough22 import unpack,scale
from separate22 import (b,sha,get,array,D,save,SOURCE,CARD,ARCH,chem,tokens,singular,rows,context)
RNG=69177531
MODES=['all','compound','protein']
PLAN=Path(__file__).with_name('SIGNS.md')

def distribution(views):
    s=np.mean([context(v)for v in views],axis=0)
    return .38*softmax((.65*s).astype('f'),axis=1)+.62*softmax((2.15*s).astype('f'),axis=1)

def shuffled(mode,seed):
    rng=np.random.default_rng(seed)
    if mode=='all':
        return Y[rng.permutation(len(Y))]
    labels=DIDX if mode=='compound'else TIDX
    a=np.argsort(labels,kind='stable')
    u=np.lexsort((rng.random(len(Y)),labels))
    moved=np.empty_like(Y);moved[a]=Y[u]
    np.testing.assert_array_equal(np.bincount(labels,weights=Y),np.bincount(labels,weights=moved))
    return moved
def factors(y):
    m=sp.csr_matrix(((DEG*(2*y-1)).astype('f'),(DIDX,TIDX)),shape=(Q.shape[1],P.shape[1]))
    u,s,v=randomized_svd(m,n_components=128,n_iter=7,random_state=247519)
    return rows(Q@(u*np.sqrt(s))),rows(P@(v.T*np.sqrt(s)))
def evaluate(pair):
    a,h=pair
    values=[]
    for length,blocks in CUTS:
        x=np.full(length,np.nan,'f')
        for j,d,t,u,v in blocks:
            def tr(src,train,test):
                w=src[train];sd=w.std(0,keepdims=True)
                z=(src[test]-w.mean(0,keepdims=True))/sd.clip(1.e-5)
                return rows(np.where(sd>.00001,z.clip(-5.,5.),0.).astype('f'))
            x[j]=(tr(a,u,d)*tr(h,v,t)).sum(1)
        assert np.isfinite(x).all()
        values.append(x)
    return np.stack(values)
def task(key):
    mode,r=key
    seed=RNG+8693*r
    y=shuffled(mode,seed)
    v=evaluate(factors(y))
    err=None
    if mode=='all'and r==0:
        err=float(np.max(abs(v-BASE)))
        b.log('PERMUTED REPLAY',err)
        assert err<.00005
    stats=dict(mode=mode,number=r,rng=seed,changed=int((Y!=y).sum()),
                 signs=b.digest(y),predictions=b.digest(v),replay=err)
    return mode,r,v,stats
def run(tag,label,restriction,atlas,n):
    global DEG,DIDX,TIDX,Q,P,Y,BASE,CUTS
    n=int(n)
    start=time.monotonic()
    other={'bindingdb':'biosnap','biosnap':'bindingdb'}[tag]
    assert restriction in ('strict','distinct')
    assert sha(SOURCE/'signed.json')==CARD
    control=get(SOURCE/'signed.json')
    assert sha(SOURCE/'indices.npz')==control['fingerprint']
    assert sha(Path(__file__).with_name('external22.py'))==control['code']
    out=ARCH/label/tag
    out.mkdir(exist_ok=True,parents=True)
    assert not (out/'signed.json').exists()
    s=array(SOURCE/'indices.npz',[other+'_'+restriction])[other+'_'+restriction]
    assert len(s)==control['cohorts'][other][restriction]['eligible']
    assert sha(D/(tag+'.npz'))==control['panels'][tag][1]
    p=D/(other+'.npz')
    assert sha(p)==control['panels'][other][1]
    keys=['graph','bits','ph','esm']
    x=array(p,keys)
    a=array(D/(tag+'.npz'),keys)
    with np.load(p,allow_pickle=False)as f:
        idx,d=np.unique(f['drug'][s],return_inverse=True)
        tar,t=np.unique(f['t'][s],return_inverse=True)
        y=f['y'][s].astype('f')
    d=d.ravel();t=t.ravel()
    assert set(y)=={0.,1.}
    info=control['cohorts'][other][restriction]
    assert len(idx)==info['molecules']and len(tar)==info['proteins']
    b.log('PURGED',tag,other,restriction,len(y),len(idx),len(tar),float(y.mean()))
    data,stamp=unpack(tag,atlas)
    assert get(ARCH/atlas/tag/'signed.json')['restriction']==restriction
    view=chem(a,x,idx);Q=distribution(view)
    del view
    v=sum(singular(a['esm'][:,j],x['esm'][tar,j]) for j in range(2))/2
    w=singular(a['ph'],x['ph'][tar])
    P=distribution([v,w]+[tokens(name,tag,(other,tar)) for name in ('triplet','long_word','reduced_pattern')])
    del x,a,v,w
    DIDX,TIDX,Y=d,t,y
    DEG=((np.bincount(d).astype('f')[d]+1.5)*(np.bincount(t).astype('f')[t]+1.5))**-.33
    CUTS=[]
    for sd in b.SEEDS:
        z=b.pack(tag,sd)
        blocks=[]
        for c in range(16):
            i,j=b.cut(z['fold'],c);b.disjoint(z,i,j)
            blocks.append((j,z['drug'][j],z['t'][j],np.unique(z['drug'][i]),np.unique(z['t'][i])))
        CUTS.append((len(z['drug']),blocks))
    def use(label):
        return evaluate((data['d_'+label],data['t_'+label]))
    BASE=use('permuted');true=use('signed')
    packet={'aligned':true,'reported':use('presence'),'residual':use('conditional'),'prior':BASE}
    with threadpool_limits(1):
        difference=float(np.max(np.abs(evaluate(factors(Y))-true)))
        assert difference<.00005,difference
        del data
        audit=[]
        tasks=[(mode,r) for r in range(n) for mode in MODES]
        with ProcessPoolExecutor(max_workers=min(b.THREADS,16),mp_context=mp.get_context('fork'))as pool:
            for mode,r,v,doc in pool.map(task,tasks):
                if mode not in packet:packet[mode]=np.empty((n,*true.shape),'f')
                packet[mode][r]=v;audit.append(doc)
                if len(audit)%24==0:b.log('ISSUED',len(audit),time.monotonic()-start)
    for mode in MODES:
        assert len(set(p['signs']for p in audit if p['mode']==mode))==n
    save(out/'signs.npz',**packet)
    b.write(out/'signed.json',dict(tag=tag,donor=other,source=stamp,restriction=restriction,labels=False,
        recipient='axes and split membership only',replay=difference,plan=sha(PLAN),code=sha(Path(__file__)),
        n=n,donor_count=len(y),assessments=audit,forecasts=sha(out/'signs.npz'),seconds=time.monotonic()-start))
    b.log('SEALED',tag,sha(out/'signed.json'),time.monotonic()-start)
if __name__=='__main__':run(*sys.argv[1:])
