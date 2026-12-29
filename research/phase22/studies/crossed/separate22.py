"""Supervised geometry from a different, endpoint-disjoint development source.

All source projections are fixed without reading any recipient outcome.
Neither auxiliary study contributes a shared molecular connectivity or
protein sequence. Purge every source cluster containing a close analogue.
"""
from pathlib import Path
import os,sys,time,json
import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
from reference19 import D,sha,get,array,save
import base20 as b
from scipy.special import softmax,expit
ROOT=Path(os.environ['XXII'])
SOURCE=ROOT/'inputs/crossed/externalA'
CARD='d76dd019bc110b83a76b2555a92609ad554bfcb5b10b31308d089829153ec780'
ARCH=ROOT/'results/crossed'
PINS={'bindingdb':'5c33700113d7db2837b7c336479b6b4d0915f2518c4defa102ee5a3193f62239',
      'biosnap':'01d97ab979bb81128f57aebaf247af9c55256c50db5cba1e75e7fe419f3174f2'}
def rows(x):
    return (x/np.maximum(1.e-7,np.linalg.norm(x,axis=1,keepdims=True))).astype('f')
def tokens(name,tag,src):
    def entry(label):
        p=ARCH/'wordsB'/label
        assert sha(p/'signed.json')==PINS[label]
        f=p/(name+'.npz');idx=p/(name+'.npy')
        rec=get(p/'signed.json')['tables'][name]
        assert sha(f)==rec['matrix']and sha(idx)==rec['keys']
        return np.load(idx,allow_pickle=False),sp.load_npz(f)
    keys,a=entry(tag);ref,z=entry(src[0])
    # Include the full normalisation denominator on each molecule or
    # sequence. The shared dictionary contains no frequencies or outcomes.
    def normal(x):
        y=x.copy()
        y.data=np.sqrt(np.minimum(9.,y.data))
        return (sp.diags(1./np.sqrt(y.multiply(y).sum(1).A1.clip(1.e-4)))@y).tocsr()
    a=normal(a);z=normal(z[src[1]])
    _,i,j=np.intersect1d(keys,ref,assume_unique=True,return_indices=True)
    return (a[:,i]@z[:,j].T).toarray().astype('f')
def singular(u,v):
    reference=v.mean(0)
    return rows(u-reference)@rows(v-reference).T
def chem(a,x,idx):
    w=np.zeros((len(a['bits']),len(idx)),'f')
    for lane in range(5):
        f=np.unpackbits(a['bits'][:,lane],axis=1).astype('f')
        g=np.unpackbits(x['bits'][idx,lane],axis=1).astype('f')
        n=f@g.T
        w+=n/np.maximum(1,f.sum(1,keepdims=True)+g.sum(1)-n)*.2
    v=sum(singular(a['graph'][:,i],x['graph'][idx,i])for i in range(3))/3
    return w,v
def prior(y,i,n):
    raw=np.bincount(i,weights=y,minlength=n)
    count=np.bincount(i,minlength=n)
    return (raw+.4)/(count+.8)
def basis(d,t,y):
    rows=int(d.max())+1;cols=int(t.max())+1
    w=np.bincount(d).astype('f');v=np.bincount(t).astype('f')
    a=prior(y,d,rows);c=prior(y,t,cols)
    # Iteratively estimate a source response baseline for both drug
    # and protein. This uses no recipient-specific estimate of support.
    center=np.log(y.mean()/(1-y.mean()))
    f=np.zeros(rows);g=np.zeros(cols)
    for step in range(25):
        u=expit(center+f[d]+g[t])
        f=.55*f+.45*(np.bincount(d,weights=y-u)+.22*w*f)/(1+.22*w)
        u=expit(center+f[d]+g[t])
        g=.55*g+.45*(np.bincount(t,weights=y-u)+.22*v*g)/(1+.22*v)
    residual=y-expit(center+f[d]+g[t])
    degree=((w[d]+1.5)*(v[t]+1.5))**-.33
    order=np.random.default_rng(69177531).permutation(len(y))
    scores={'presence':np.ones_like(y),'signed':2*y-1,'conditional':2*residual,'permuted':2*y[order]-1}
    table={}
    for name,z in scores.items():
        mat=sp.csr_matrix(((degree*z).astype('f'),(d,t)),shape=(rows,cols))
        left,s,right=randomized_svd(mat,n_components=128,n_iter=7,random_state=247519)
        l=left*np.sqrt(s);r=right.T*np.sqrt(s)
        table[name]=l,r
    return table,np.column_stack([a,f,np.log1p(w)]).astype('f'),np.column_stack([c,g,np.log1p(v)]).astype('f')
def context(x):
    mean=x.mean(1,keepdims=True)
    u=(x-mean)/np.maximum(x.std(1,keepdims=True),1.e-5)
    return 1.58*np.arcsinh(u.clip(-20.,20.))
def project(view,key,bank,props,accum):
    axis=0 if key=='d'else 1
    shifts=[]
    scaled=[context(v)for v in view]
    score=np.mean(scaled,axis=0)
    records=[]
    for k,v in enumerate(view):
        w=softmax((1.45*scaled[k]).astype('f'),axis=1)
        records.extend([w@props,np.column_stack([v.mean(1),v.std(1),v.max(1),(w*w).sum(1)])])
    for temp in (.65,2.15):
        mat=softmax((temp*score).astype('f'),axis=1)
        shifts.append(mat)
        records.append(mat@props)
    prob=.38*shifts[0]+.62*shifts[1]
    accum[key+'_rates']=np.column_stack(records)
    # Row-standardise against external axes only. A fixed random
    # projection of similarities is the unsupervised reference.
    ref=rows(prob-prob.mean(1,keepdims=True))
    rng=np.random.default_rng(823515+axis)
    sketch=rng.normal(size=(prob.shape[1],192)).astype('f')
    geometry=ref@sketch
    accum[key+'_reference']=rows(geometry)
    for name,v in bank.items():
        component=prob@v[axis]
        accum[key+'_'+name]=rows(component)
        accum[key+'_'+name+'_other']=rows(shifts[0]@v[axis])
    return prob
def run(tag,label,restriction):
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
    bank,ligands,receptors=basis(d,t,y)
    packet={}
    u,v=chem(a,x,idx)
    b.log('CHEMICAL',u.shape,v.shape,float(u.max()),float(v.max()))
    Q=project([u,v],'d',bank,ligands,packet)
    del u,v
    # Use independent pretrained sequence views and local sequence words.
    v=sum(singular(a['esm'][:,j],x['esm'][tar,j]) for j in range(2))/2
    w=singular(a['ph'],x['ph'][tar])
    s0=tokens('triplet',tag,(other,tar))
    s1=tokens('long_word',tag,(other,tar))
    s2=tokens('reduced_pattern',tag,(other,tar))
    P=project([v,w,s0,s1,s2],'t',bank,receptors,packet)
    b.log('PROTEIN',v.shape,float(s1.max()))
    # Teacher expectation and residual are evaluated on the Cartesian
    # product. Study-specific pair masks never enter the transformation.
    assign=sp.csr_matrix((np.ones(len(y),'f'),(d,t)),shape=(len(idx),len(tar)))
    m=sp.csr_matrix((y,(d,t)),shape=assign.shape)
    for mode,mat in [('reported',assign),('positive',m)]:
        packet['ax_'+mode]=(Q@mat)@P.T
    den=packet['ax_reported']
    packet['ax_rate']=(packet['ax_positive']+.0001*y.mean())/(den+.0001)
    packet['ax_support']=np.log(np.maximum(1.e-10,den))
    for k in packet:
        packet[k]=np.asarray(packet[k],'f')
        assert np.isfinite(packet[k]).all()
    save(out/'atlas.npz',**packet)
    b.write(out/'signed.json',dict(control=CARD,restriction=restriction,tag=tag,donor=other,
        rows=len(y),molecules=len(idx),proteins=len(tar),labels=b.digest(y),source_indices=b.digest(s),
        private_prediction_axes_only=True,recipient_outcomes=False,version=sha(Path(__file__)),
        matrices={k:list(x.shape)for k,x in packet.items()},atlas=sha(out/'atlas.npz')))
    b.log('SEALED',sha(out/'signed.json'),len(packet),time.monotonic()-start)
if __name__=='__main__':run(*sys.argv[1:])
