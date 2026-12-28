"""Receptor-identity-free model features. Each molecule is treated independently."""
from types import SimpleNamespace as NS
import numpy as np
import cxcontract19 as io
RUNS=('baseline','chemistry','sequence','directions','full','reassigned','exchange','report')
SEEDS=(104729,172363,641249)
SCHEDULE=[(a,b)for b in SEEDS for a in RUNS]
OUTPUTS=('observed','response','active')
WIDTH=32

def load(c,lock,fields='row ids index rank seq temporal original known early swap veto train_group'):
    src=io.pin(c.output/'source.json',lock)
    assert not src['later_labels'] and src['pretrained']==io.INDEX
    io.equal(src['data'],{k:list(v)for k,v in io.DATA.items()},'contracts')
    a=io.npfile(io.verified(c.output/'samples.npz',src['results']['samples.npz']),fields)
    b=io.npfile(io.verified(c.models/'edges.npz',src['results']['edges.npz']),
        'graph perm edge_names support names targets known past')
    assert tuple(b.edge_names)==('ligand','paper','agreement','family','function','process','place','sequence','contrast')
    assert tuple(b.names)==('ligand','paper','strength','rate','family','function','process','place')
    io.equal(a.known,b.known,'support')
    io.equal(np.flatnonzero(b.known),b.targets,'graph axis')
    assert io.sig(a.row)==src['rows'] and a.ids.shape==(42351,WIDTH)
    return a,b,src

def relational(b,arm):
    # The exact same graph, apart from the nominated control channels.
    g=b.graph.astype('f4')
    z=b.support.copy()
    if arm in ('baseline','chemistry','sequence','directions'):
        g.fill(0.)
        z[:,4:]=0.
    if arm=='reassigned':
        p=b.perm
        g[:,:,3:]=g[p[:,None],p[None],3:]
        z[:,4:]=z[p,4:]
    if arm=='report':
        g[:,:,[2,8]]=0.
        z[:,3]=0.
    g*=np.array([4.,4.,4.,2.,2.,2.,2.,1.,1.],'f4')
    return g,z

def node(a,s,arm,ix):
    assert arm in RUNS
    ids=a.ids[ix];rank=a.rank[ix];h=a.original[ix].astype('f4')
    keep=a.known[ids];seq=a.seq[ix].astype('f4');recent=a.temporal[ix].astype('f4')
    pad=WIDTH-18
    cols=[];names=[]
    def add(name,v,lead=False):
        nonlocal names
        assert v.ndim==2 and len(v)==len(ids)
        if v.shape[1]==18:
            v=np.pad(v,((0,0),(0,pad)))
        assert v.shape==ids.shape
        cols.append(v.astype('f4'));names.append(name)
        if lead:
            x=np.where(keep,v,-1.e4)
            max1=x.max(1,keepdims=True)
            max2=np.partition(x,-2,axis=1)[:,-2:-1]
            add(name+'_margin',v-np.where(x==max1,max2,max1))
    for j in range(5):
        r=rank[:,:,j]
        add('rank'+str(j),np.where(r>0,1./np.sqrt(np.maximum(r,1)),0.))
    add('agreement',(rank>0).sum(2),True)
    add('leader',(rank==1).sum(2))
    add('seats',np.broadcast_to(keep[:,:10].sum(1,keepdims=True),keep.shape))
    add('existing',np.broadcast_to(np.arange(WIDTH)<18,keep.shape))
    for j,key in enumerate(('ligand','paper','total','fraction','domain','function','process','location')):
        add('prior_'+key,s[a.index[ix],j])
    # Only the first eighteen have the donor archive's fine grained local evidence.
    controlled=arm=='report'
    for j,key in enumerate(('obs','a','w','radius','peak','mass','amass','wmass','total','acount','wcount')):
        value=h[:,:,j]
        if controlled and j in (1,2,6,7,9,10):value=value*0.
        add(key,value,j in (0,1,2,3,5,6))
    add('local_sign',(h[:,:,1]-h[:,:,2])*(not controlled),True)
    for j,start in enumerate((11,22)):
        x=h[:,:,start:start+11].copy()
        if controlled:x[:,:,[1,2,7,8]]=0.
        for k,key in enumerate(('n','prior','mixed','docs','near','mass','influence','sign','within')):
            add(key+str(j),x[:,:,k],k in (4,5,7,8))
        add('combined'+str(j),x[:,:,4]*(1.+x[:,:,1]+x[:,:,7]),True)
    if arm in ('baseline','chemistry'):
        seq.fill(0.)
    if controlled:
        # The archived competitor count and lead derive from report + 0.4 sign.
        seq[:,:,[1,3,4,5]]=0.
    for j,key in enumerate(('report','sign','consensus','sd','competitors','lead')):
        add('sequence_'+key,seq[:,:,j],j in (0,1))
    if arm in ('baseline','sequence'):
        recent.fill(0.)
    if arm=='chemistry':recent[:,:,:3]=0.
    if arm=='exchange':
        recent[:,:,[1,4,7,9]]=recent[:,:,[2,5,8,10]]
    if controlled:recent[:,:,[1,4,7,9]]=0.
    for j,key in ((0,'exposure'),(1,'sign'),(3,'chemical'),(4,'chemical_sign'),(6,'size'),(7,'confidence'),(9,'prior')):
        add('temporal_'+key,recent[:,:,j],j in (0,1,3,4))
    out=np.stack(cols,2)
    assert len(names)==len(set(names)) and np.isfinite(out).all()
    return out,tuple(names),keep

def dataset(a,b,arm):
    assert arm in RUNS and len(a.early)==20881
    g,s=relational(b,arm)
    n=len(a.early)
    def inp(ix):return node(a,s,arm,ix)
    sample,columns,_=inp(slice(0,1))
    out=np.empty((len(a.ids),WIDTH,len(columns)),'f4')
    for i in range(0,len(a.ids),1152):
        sl=slice(i,i+1152)
        out[sl],keys,mask=inp(sl)
        assert columns==keys
    io.equal(out[:1],sample,'single query')
    allowed=a.known[a.ids]
    assert np.array_equal(allowed,a.index<len(b.targets)) and allowed.sum(1).min()>=14
    ok=allowed[:n]&(~a.veto[:n,None])
    ref=out[:n][ok]
    mu=ref.mean(0,dtype='f8').astype('f4')
    sd=np.maximum(ref.std(0,dtype='f8'),.04).astype('f4')
    del ref
    out-=mu;out/=sd;np.clip(out,-7.,7.,out=out)
    out[~allowed]=0.
    lab=a.swap if arm=='exchange'else a.early
    assert not np.any(lab[~allowed[:n]]) and np.isin(lab,(-1,0,1)).all()
    return NS(x=out,allowed=allowed,y=lab,n=n,columns=columns,edge=g,mu=mu,sd=sd)

