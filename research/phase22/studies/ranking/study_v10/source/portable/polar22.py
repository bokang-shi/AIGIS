"""Development-only top-two intervention from anonymous polar chemistry.

The caller provides ten distinct original master target addresses per row,
the input SMILES and a full external eligibility screen. The bundle holds
hashed local environments and historical pairwise assay contrasts. Keep
the bundle private. The operator has no access to other submitted rows,
their activities, group memberships or paper metadata.
"""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace as NS
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
P=2637
CHANNELS=('hetero','ring')

@lru_cache(maxsize=65000)
def key(value):
    return int.from_bytes(hashlib.blake2b(value.encode('ascii'),digest_size=8).digest(),'little')
def canonical(v):
    a=v+v
    return min(min(tuple(x[i:i+len(v)])for i in range(len(v)))for x in (a,a[::-1]))
def atom_type(a):
    number=a.GetAtomicNum()
    positive=a.GetFormalCharge()
    atom=a.GetSymbol()
    h=a.GetTotalNumHs(includeNeighbors=True)
    if positive:return atom+('+'if positive>0 else'-')
    if number==6:return 'a'if a.GetIsAromatic()else'c'
    if number in (9,17,35,53):return 'X'
    if number in (7,8,16,15,34):
        return atom+('H'if h else'')
    return '*'
def arms(chem,adj,i):
    carbon=lambda v:v in ('a','c')
    handles=[]
    for j in adj[i]:
        if carbon(chem[j]):
            others=''.join(sorted(chem[x]for x in adj[j]if x!=i and not carbon(chem[x])))
            handles.append(chem[j]+'_'+others)
        else:handles.append(chem[j])
    return ':'.join(sorted(handles))
def descriptors(text):
    from rdkit import Chem
    m=Chem.MolFromSmiles(text if isinstance(text,str)else text.decode())
    if m is None or not m.GetNumAtoms():raise ValueError('unparseable SMILES')
    chem=[atom_type(a)for a in m.GetAtoms()]
    atoms=list(m.GetAtoms())
    neighbors=[[b.GetIdx()for b in atom.GetNeighbors()]for atom in atoms]
    in_ring=[a.IsInRing()for a in atoms]
    def atom(v):
        a=atoms[v]
        return chem[v]+('%d%d%d'%(a.GetDegree(),a.GetTotalNumHs(includeNeighbors=True),int(in_ring[v])))
    main=[atom(i)for i in range(len(atoms))]
    result=[Counter(),Counter()]
    def mark(j,*fields):
        result[j-1][key('/'.join(fields))]+=1
    ring_body=('a','c')
    def collapse(t):
        if t in ('OH','NH','SH'):return 'd'
        if t in ('N','O','S','P'):return 'p'
        if t in ('a','c'):return 'h'
        if t=='X':return 'x'
        return 'e'
    polar=[collapse(c)for c in chem]
    extra=[arms(chem,neighbors,i)for i in range(len(atoms))]
    for i,x in enumerate(atoms):
        adj=neighbors[i]
        if polar[i]in ('d','p','e'):
            mark(1,'polar',chem[i],extra[i])
            for j in adj:
                mark(1,'one',chem[i],main[j],extra[j])
                for k in neighbors[j]:
                    if k==i:continue
                    mark(1,'two',chem[i],main[j],main[k])
                    mark(1,'extended',chem[i],main[j],main[k],extra[k])
    rings=[list(r)for r in m.GetRingInfo().AtomRings()]
    for ring in rings:
        size=len(ring)
        if size<3 or size>24:continue
        inside=set(ring)
        backbone=[chem[i]for i in ring]
        category='.'.join(canonical(backbone))
        out=[[v for v in neighbors[i]if v not in inside]for i in ring]
        terminal=[':'.join(sorted(chem[v]for v in ext))or'_'for ext in out]
        loose=[':'.join(sorted(polar[v]for v in ext))or'_'for ext in out]
        distant=[]
        for ext in out:
            polar_two=[polar[z]for v in ext for z in neighbors[v]if z not in inside]
            distant.append(''.join(sorted(x for x in polar_two if x in ('d','p','e')))or'.')
        for j,i in enumerate(ring):
            if out[j]:
                mark(2,'attachment',category,chem[i],terminal[j])
                mark(2,'group',category,loose[j],distant[j])
                mark(2,'boundary',category,chem[i],terminal[j],extra[i])
            if chem[i]in ring_body and not out[j]:continue
            for l in range(j+1,size):
                k=ring[l]
                if chem[k]in ring_body and not out[l]:continue
                delta=str(min(l-j,size+j-l))
                a,b=sorted([backbone[j]+'_'+terminal[j],backbone[l]+'_'+terminal[l]])
                mark(2,'separation',category,delta,a,b)
                mark(2,'family',str(size),delta,a,b)
    for j,r in enumerate(result):
        if not r:mark(j+1,'absent')
    return result

def expand(x):
    # A soft count kernel, plus occurrence above successive abundance
    # thresholds. Each activation can fire at most once per ligand.
    hist=x.indices
    col,back=np.unique(hist,return_inverse=True)
    m=len(col)
    sizes=np.diff(x.indptr)
    row=np.repeat(np.arange(x.shape[0],dtype='i4'),sizes)
    part=back.ravel().astype('i4')
    r=[row];c=[part]
    for j,t in enumerate((2,3,5),1):
        use=x.data>=t
        if not np.any(use):break
        r.append(row[use]);c.append(part[use]+m*j)
    def stack(v):return np.concatenate(v)if len(v)>1 else v[0]
    r=stack(r);c=stack(c)
    A=csr_matrix((np.ones(len(r),'f'),(r,c)),shape=(x.shape[0],4*m))
    weights=np.array([1.,.67,.52,.40],'f').repeat(m)
    B=csr_matrix((np.sqrt(x.data,dtype='f'),part,x.indptr),shape=(x.shape[0],m))
    return A,weights,B

def packed(rows):
    """Serialize a sequence of nonempty fragment-count dictionaries."""
    n=np.asarray([len(row)for row in rows],dtype='i4')
    if not np.all(n>0):raise ValueError('missing descriptors')
    return dict(ptr=np.r_[0,n.cumsum()].astype('i4'),
         token=np.fromiter((k for row in rows for k in sorted(row)),dtype='u8'),
         count=np.fromiter((row[k]for row in rows for k in sorted(row)),dtype='u2'))

def field(pkt,name):
    return NS(**{k:pkt[name+'_'+k]for k in ('ptr','token','count')})

def combine(bank,locations,x):
    first=bank.ptr[locations]
    length=bank.ptr[locations+1]-first
    ptr=np.r_[0,length.cumsum()].astype('i4')
    address=np.repeat(first-ptr[:-1],length)+np.arange(ptr[-1])
    raw=np.r_[bank.token[address],x['token']]
    order,code=np.unique(raw,return_inverse=True)
    weight=np.r_[bank.count[address],x['count']]
    tree=np.r_[ptr,x['ptr'][1:]+ptr[-1]]
    return csr_matrix((weight,code.ravel().astype('i4'),tree),shape=(len(tree)-1,len(order)))

def weighted(A,w,y,groups):
    """Weigh motifs by signed prevalence and scaffold-adjusted prevalence."""
    n=len(y)
    ix,num=np.unique(groups,return_inverse=True,return_counts=True)[1:]
    scale=1./np.sqrt(num[ix.ravel()])
    label=np.stack((y>0,y<0),1).astype('f')
    matched=A[:n].T@np.c_[label,label*scale[:,None]]
    def difference(x,sizes):
        a,b=((x+.5)/(sizes+1.)).T
        valid=(x.sum(1)>=2.)&(x.sum(1)<sizes.sum()-.5)
        return (a-b)*valid
    raw=difference(matched[:,:2],label.sum(0))
    alt=difference(matched[:,2:],label.T@scale)
    support=matched[:,:2].sum(1)
    strength=np.sqrt((support+.5)*(n-support+.5)/(n+1))
    weight=w*np.minimum(1.,strength/1.65)*((support>=2)&(support<n))
    direction=np.sqrt(np.abs(raw)*np.maximum(0.,np.sign(raw)*alt))
    result=weight*direction
    A.data=np.sqrt(result[A.indices]).astype('f')
    return A

def overlap(x,n):
    receiver=x[n:]
    historical=x[:n]
    cross=(receiver@historical.T).toarray()
    norm=np.asarray(receiver.multiply(receiver).sum(1))
    ref=np.asarray(historical.multiply(historical).sum(1)).T
    return cross/np.maximum(.00001,norm+ref-cross)

def score(history,rows,y,groups):
    n=len(y)
    x=combine(history[0],history[1],packed(rows))
    A,w,B=expand(x)
    v=overlap(weighted(A,w,y,groups),n)
    d=v[:,y>0].mean(1)-v[:,y<0].mean(1)
    return d,overlap(B,n).max(1)

def load(path,sha256):
    path=Path(path)
    with path.open('rb')as handle:
        if hashlib.file_digest(handle,'sha256').hexdigest()!=sha256:
            raise ValueError('untrusted model digest')
    with np.load(path,allow_pickle=False)as z:
        model=NS(**{k:z[k]for k in ('pair','ptr','rows','sign','group','axis')},
            bank=[field(z,c)for c in CHANNELS])
    if not np.all(np.diff(model.pair)>0)or not np.all(np.diff(model.ptr)>=45):
        raise ValueError('unrecognised historical bundle')
    if len(model.ptr)!=1+len(model.pair)or model.ptr[-1]!=len(model.sign):
        raise ValueError('invalid history boundaries')
    if not np.all(np.abs(model.sign)==1):raise ValueError('invalid preference')
    pos=np.add.reduceat((model.sign>0).astype('i4'),model.ptr[:-1])
    total=np.diff(model.ptr)
    model.prior=(pos*2.-total)/(total+2.)
    if not np.all((np.minimum(pos,total-pos)>=10)&(np.abs(model.prior)>.05)&(np.abs(model.prior)<.86)):
        raise ValueError('historical eligibility failed')
    return model

def assess(model,order,smiles,enabled):
    order=np.asarray(order);enabled=np.asarray(enabled)
    n=len(order)
    if order.shape!=(n,10)or len(smiles)!=n or enabled.shape!=(n,)or enabled.dtype!=np.bool_:
        raise ValueError('expected aligned [n,10], n SMILES, n eligibility flags')
    if order.dtype.kind not in 'iu'or not np.isin(order,model.axis).all()or not np.all(np.diff(np.sort(order.astype('i8'),1),axis=1)>0):
        raise ValueError('expected ten distinct supported master targets')
    b,a=order[:,:2].astype('i8').T
    code=P*np.minimum(a,b)+np.maximum(a,b)
    orientation=np.where(a<b,1.,-1.)
    idx=np.searchsorted(model.pair,code).clip(max=len(model.pair)-1)
    eligible=enabled&(model.pair[idx]==code)&(model.prior[idx]*orientation<0.)
    scores=np.zeros(n,'f');domain=np.zeros(n,'f')
    for i in np.unique(idx[eligible]):
        tr=slice(*model.ptr[i:i+2])
        examples=np.flatnonzero(eligible&(idx==i))
        for offset in range(0,len(examples),512):
            q=examples[offset:offset+512]
            values=[descriptors(smiles[j])for j in q]
            args=model.sign[tr],model.group[tr]
            polar,close=score((model.bank[0],model.rows[tr]),[a[0]for a in values],*args)
            ring,_=score((model.bank[1],model.rows[tr]),[a[1]for a in values],*args)
            scores[q]=(.70*polar+.30*ring)*orientation[q]
            domain[q]=close
    changed=eligible&(scores>.20)&(domain>=.38)
    return NS(changed=changed,eligible=eligible,similarity=domain,margin=scores)

def issue(order,decision):
    result=np.array(order,copy=True)
    result[decision.changed,:2]=result[decision.changed,:2][:,::-1]
    return result
