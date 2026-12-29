"""Leave-owner-out projections using only the chemistry of one submitted library."""
from pathlib import Path
from types import SimpleNamespace as Box
import ctypes,shutil,subprocess
import numpy as np
from threadpoolctl import threadpool_limits
import context_kernel20 as search
import full_vote20 as molecular
from roster20 import sha

WEIGHTS=.7*np.asarray(search.PRIMARY)+.3*np.asarray(search.SECONDARY)
RIDGE=.15
POWER=.85
COUNTS=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')


def prepare(fp,links):
    n=len(fp)
    if not n or fp.dtype!=np.uint8 or fp.shape!=(n,5,256):
        raise ValueError('Packed molecular input required')
    if links.shape!=(n,2*search.K) or links.dtype.kind!='i':
        raise ValueError('Invalid speaker list')
    if links.min() < -1 or links.max()>=n or np.any(links==np.arange(n)[:,None]):
        raise ValueError('Invalid or self-referencing edge')
    return np.ascontiguousarray(fp),np.ascontiguousarray(links,dtype='i4')


def numpy_gram(fp,links):
    fp,links=prepare(fp,links)
    n=len(fp)
    levels=np.column_stack((np.arange(n),links))
    width=levels.shape[1]
    valid=levels>=0
    ranges=levels.clip(min=0)
    table=np.zeros((n,width,width),'f8')
    mass=COUNTS[fp].sum(2,dtype='i4')
    i,j=np.tril_indices(width)
    for begin in range(0,n,96):
        sl=slice(begin,begin+96)
        a=ranges[sl][:,i]
        b=ranges[sl][:,j]
        parts=np.zeros(a.shape,'f8')
        for k,w in enumerate(WEIGHTS):
            overlap=COUNTS[fp[a,k]&fp[b,k]].sum(2,dtype='i4')
            parts+=w*(overlap/np.maximum(1,mass[a,k]+mass[b,k]-overlap))
        value=np.where(valid[sl][:,i]&valid[sl][:,j],parts**2,0.)
        table[sl,i,j]=value
        table[sl,j,i]=value
    return table


def compile_gram(where):
    source=Path(__file__).with_suffix('.cpp')
    compiler=shutil.which('g++')
    if not compiler:
        raise FileNotFoundError('g++')
    flags=['-std=c++17','-O3','-fPIC','-march=native','-shared','-ffp-contract=off']
    where=Path(where)
    where.mkdir(exist_ok=True,parents=True)
    output=where/'coherence.so'
    subprocess.run([compiler,*flags,str(source),'-o',str(output)],check=True)
    library=ctypes.CDLL(str(output))
    fn=library.coherence
    fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*3
    fn.restype=ctypes.c_int
    def calculate(fp,links):
        a,e=prepare(fp,links)
        n,width=links.shape
        gram=np.empty((n,width+1,width+1),'f8')
        status=fn(n,width,a.ctypes.data,e.ctypes.data,gram.ctypes.data)
        if status:
            raise ValueError('Malformed covariance input')
        return gram
    rng=np.random.default_rng(659137)
    for n in [1,12,37]:
        fp=rng.integers(0,256,(n,5,256),'u1')
        fp[0]=0
        fp[-1,2]=0
        links=np.full((n,2*search.K),-1,'i4')
        for i in range(n):
            use=rng.permutation(np.flatnonzero(np.arange(n)!=i))[:links.shape[1]]
            links[i,:len(use)]=use
        np.testing.assert_allclose(calculate(fp,links),numpy_gram(fp,links),rtol=0.,atol=2.e-15)
    return calculate,dict(compiler=compiler,flags=flags,version=sha(source),tested=50)


def rotation(graph):
    """Rotate within the same authorised library, retaining no self edge or duplicate."""
    ref=graph.reference
    n=len(ref)
    if np.unique(graph.unit).size!=1 or not graph.clear.all():
        raise ValueError('Use one isolated and already screened library')
    if n<2:
        return graph
    code=np.full(int(np.max(graph.omit))+1,-1,'i4')
    if np.unique(graph.omit[ref]).size!=n:
        raise ValueError('One representative per alias group required')
    code[graph.omit[ref]]=np.arange(n)
    active=graph.edge>=0
    owner=code[graph.omit]
    assert np.all(owner>=0)
    original=code[graph.omit[graph.edge.clip(min=0)]]
    own=owner[:,None]
    # Express each sender in the sorted order with its receiver removed.
    start=original-(original>own)
    shifted=(start+max(1,(n-1)//2))%(n-1)
    other=ref[shifted+(shifted>=own)]
    result=Box(**vars(graph))
    result.edge=np.where(active,other,-1).astype('i4')
    if n>2:
        assert (result.edge[active]!=graph.edge[active]).all()
    return result


def normalise(values):
    mass=values.sum(1,keepdims=True)
    return np.divide(values,mass,out=np.zeros_like(values),where=mass>1.e-12)


def conditional(fp,links,*,gram=numpy_gram):
    """Estimate unique support. Return redundant, signed and positive controls separately."""
    x=gram(fp,links)
    if not np.allclose(x,x.transpose(0,2,1),atol=1.e-14) or not np.isfinite(x).all():
        raise ValueError('Invalid covariance geometry')
    k=x[:,1:,0]
    c=x[:,1:,1:]
    matrix=c+RIDGE*np.eye(links.shape[1])
    with threadpool_limits(1,user_api='blas'):
        coefficients=np.linalg.solve(matrix,k[:,:,None])[:,:,0]
    resolved=np.einsum('nj,nj->n',k,coefficients)
    if not (np.all(resolved>=-1.e-10) and np.all(resolved<=x[:,0,0]+1.e-10)):
        raise ValueError('Covariance violates variance bounds')
    assert np.max(np.abs(np.where(links<0,coefficients,0.)))<1.e-12
    share=POWER*np.clip((resolved-.02)/.42,0.,1.)
    positive=np.maximum(coefficients,0.)
    weights=normalise(positive)
    assert np.all((share==0)|(weights.sum(1)>.99999))
    signed=coefficients/np.maximum(1.,np.sum(np.abs(coefficients),axis=1,keepdims=True))
    return Box(share=share,active=(links>=0).any(1),weights=weights,direct=normalise(k),
               signed=signed,resolved=resolved,coefficients=coefficients,k=k,
               effective=np.divide(1.,np.sum(weights*weights,axis=1),out=np.zeros(len(links),'f8'),
                                   where=weights.sum(1)>0))


def graph(fp,raw,neutral,order,*,find=search.numpy_search,gram=numpy_gram):
    g=molecular.live.voters(raw,neutral,fp,np.ones(len(fp),bool),order,search=find)
    if not g.clear.all():
        raise ValueError('Eligibility must be applied first')
    vote=molecular.geometry(g,order)
    alt=rotation(g)
    molecular.fields.validate(order,alt)
    geometry=conditional(fp,g.edge,gram=gram)
    operators={name:molecular.operator(network,weights) for name,network,weights in (
        ('projection',g,geometry.weights),('direct',g,geometry.direct),
        ('equal',g,vote.fixed),('rotated',alt,geometry.weights),('credible',g,vote.weight))}
    # Signed projection is not a probability matrix. Use a signed derivative
    # of the identical sparsity pattern to avoid any reordering of columns.
    signs=molecular.operator(g,np.abs(geometry.signed))
    signs.data=geometry.signed[g.edge>=0].copy()
    operators['signed']=signs
    return Box(g=g,p=geometry,v=vote,matrices=operators)
