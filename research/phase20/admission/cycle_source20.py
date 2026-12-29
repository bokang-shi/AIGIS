"""Fix every recorded ligand and receptor opportunity before response randomisation."""
from types import SimpleNamespace as NS
import os,sys,hashlib
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import tensor_issue20 as retained
from tensor_issue20 import source,solver,c,REGIMES
PIN=["b2cdeb905706ca3e40c9d26e8f8def26da88aefd437404a2ff5d78d527c9e963","7a0c6508bfd464da052afc2fa148004d5b8cb507a21ad8138da31fa24f7a9fdf","c4b9aa7849880f005d27acdf17feff7ad9c006555106b836caf07b5e2dd125c4","1d98630abc8f9f2a955091b3504f01fafd12bed3cae80dfa4d250dc9465c5588","18a05d04d03064cf82dffb0cc11cf370ae7947a6773f029b952e5aea177f0768","f4718b9abb2a5288986f0154b8ab307a53ddab395df6b929a9fcff3808000cac","fbb68467fca8aff2fc69cbacbe2c63d0822337c72c9264b5082199f490372466","bc79bedf64a9e63b8d6bd1e615b70943f6aecdca99c0ca442fc46319e3c03389","bec832a39960f930e76924a387e5970689861904d9ee172051c5c890dbadf382","8864ef47343fe9698205b38684ab91ec3b954d044e583b0644aeba0ba087d120","f506bccda2998ef2beb42da644fa020d9e83413a68d20770fc6e2faae2f662c8","0c13a1eb7610fdca2ee752756765683bf4e30a4f7189da6233d403436bc5597f","6ce198cba4feb5c7b7991fcb71823a7bb354987096c15113cea7433fa9229494"]
FILES=retained.FILES+('CYCLE.md','cycle_source20.py')
HOME=c.STORE/'cycles_A'
CACHE=c.CACHE/'cycles_A'
WEIGHTS=c.MODEL/'cycles_A'
def historical(tag):
    receipt=c.note(retained.HOME/(tag+'.json'),PIN[REGIMES.index(tag)])
    if not (receipt['tag']==tag and receipt['pilot']==retained.v.PILOT and not receipt['assessment'] and
            receipt['files']==c.code(retained.FILES)and tuple(receipt['arms'])==retained.ARMS):
        raise ValueError('invalid original panel')
    return receipt
def roles(context,tag):
    prior=historical(tag);b=source.select(context,tag)
    if b.report!=prior['registration']:raise ValueError('historical cohort differs')
    return b,prior
def digest(q,t,y):return dict(ligands=c.sig(q),tasks=c.sig(t),sign=c.sig(y))
def collapse(b):
    key=b.alias[b.q].astype('i8')*c.S+b.donors[b.t]
    value,first,inv,n=np.unique(key,return_index=True,return_inverse=True,return_counts=True)
    hits=np.bincount(inv.ravel(),weights=b.active)
    allowed=(hits==0)|(hits==n)
    if allowed.sum()<10:raise ArithmeticError('alias coverage')
    ids=first[allowed]
    q,t,y=b.alias[b.q[ids]],b.donors[b.t[ids]],b.active[ids].astype('i1')
    c.eq(y,hits[allowed]>0)
    assert np.all(np.diff(q.astype('i8')*c.S+t)>0)
    report=dict(alias_cells=len(n),collapsed=len(key)-len(n),conflicts=int((~allowed).sum()),
                    lost=int(n[~allowed].sum()),slots=len(q),sources=len(np.unique(t)))
    return NS(q=q.astype('i4'),t=t.astype('i4'),y=y,report=report)
def orientation(q,t,y):
    l=t+int(q.max())+1
    return np.where(y>0,q,l),np.where(y>0,l,q)
def movable(q,t,y):
    a,b=orientation(q,t,y)
    n=int(max(a.max(),b.max())+1)
    adjacency=sp.csr_matrix((np.ones(len(a),bool),(a,b)),shape=(n,n))
    if adjacency.nnz!=len(q):raise ValueError('parallel edge')
    _,label=connected_components(adjacency,directed=True,connection='strong')
    return label[a]==label[b]
def core(m):
    keep=movable(m.q,m.t,m.y)
    return NS(q=m.q[keep],t=m.t[keep],y=m.y[keep])
def margins(q,t,y):
    return np.bincount(q,weights=y).astype('i8'),np.bincount(t,weights=y).astype('i8')
def verify(q,t,y,z):
    if not np.isin(z,[0,1]).all()or z.shape!=y.shape:raise ArithmeticError('binary signs')
    for initial,new in zip(margins(q,t,y),margins(q,t,z)):c.eq(initial,new)
def cycle_round(q,t,y,rng):
    """Use a uniformly shuffled queue of outgoing edges. Each edge is popped once."""
    left,right=orientation(q,t,y)
    n=int(max(left.max(),right.max())+1)
    pool=[[]for _ in range(n)]
    for address in rng.permutation(len(q)).tolist():pool[left[address]].append(address)
    position=[-1]*n
    dead=bytearray(n)
    kept=y.copy();flips=[];decks=[]
    for i in rng.permutation(n).tolist():
        if dead[i]or not pool[i]:continue
        vertices=[i];edges=[];position[i]=0
        while vertices:
            node=vertices[-1]
            if not pool[node]:
                dead[node]=1;position[node]=-1;vertices.pop()
                if edges:edges.pop()
                continue
            edge=pool[node].pop()
            dest=int(right[edge])
            if dead[dest]:continue
            depth=position[dest]
            if depth<0:
                position[dest]=len(vertices);vertices.append(dest);edges.append(edge)
                continue
            loop=edges[depth:]+[edge]
            if len(loop)<4 or len(loop)%2:raise ArithmeticError('nonbipartite cycle')
            decks.append(len(loop))
            if rng.integers(2):flips.extend(loop)
            for vertex in vertices[depth+1:]:position[vertex]=-1
            del edges[depth:]
            del vertices[depth+1:]
    if any(pool):raise ArithmeticError('unused directed edges')
    if len(set(flips))!=len(flips):raise ArithmeticError('overlapping cycle')
    kept[flips]=1-kept[flips]
    verify(q,t,y,kept)
    return kept,dict(cycles=len(decks),maximum=max(decks,default=0),opportunities=sum(decks),reversed=len(flips))
def swap(q,t,y,seed,rounds=8):
    rng=np.random.default_rng(seed)
    v=y.copy();summary=[]
    for _ in range(rounds):
        v,stats=cycle_round(q,t,v,rng)
        summary.append(stats)
    verify(q,t,y,v)
    return v,dict(delta=int(np.count_nonzero(v!=y)),signature=c.sig(v),trace=summary)
def statistics(m):
    q=m.q;t=m.t;y=m.y
    nq=len(np.unique(q));nt=len(np.unique(t))
    pos=y>0
    def matrix(keep):
        return sp.csr_matrix((np.ones(keep.sum(),'i4'),(q[keep],t[keep])),shape=(q.max()+1,c.S))
    A=matrix(pos);B=matrix(~pos)
    substitutions=(A.T@B).astype('i8')
    variety=substitutions.multiply(substitutions.T)
    return dict(queries=nq,receptors=nt,measured=len(y),positive=int(y.sum()),
            dyads=int(variety.sum()//2),opposing_pairs=variety.count_nonzero()//2,key=digest(q,t,y))
def fixture():
    # One unique directed six-cycle, one tether to a completely fixed receptor.
    q=np.array([0,0,1,1,2,2,3,3]);t=np.array([0,1,1,2,2,0,1,3]);y=np.array([1,0,1,0,1,0,0,1],'i1')
    c.eq(movable(q,t,y),np.arange(8)<6)
    # Validate the SCC characterization directly against all feasible responses.
    rng=np.random.default_rng(17911);changed=0
    for j in range(16):
        a,b=np.indices((3,3));keep=rng.random(a.shape)>.15
        i=a[keep];k=b[keep]
        signed=rng.integers(0,2,len(i),dtype='i1')
        cands=np.unpackbits(np.arange(2**len(i),dtype='<u2').view('u1').reshape(-1,2),axis=1,bitorder='little')[:,:len(i)]
        ok=np.ones(len(cands),bool)
        for idx in (i,k):
            for h in np.unique(idx):ok&=cands[:,idx==h].sum(1)==signed[idx==h].sum()
        viable=np.any(cands[ok]!=signed,axis=0)
        c.eq(movable(i,k,signed),viable)
        v,stats=swap(i,k,signed,5881+j,5)
        if np.any((v!=signed)&~viable):raise ArithmeticError('invalid switch')
        changed+=stats['delta']
    if not changed:raise ArithmeticError('insufficient fixture')
    return dict(fixtures=16,movement=changed)
