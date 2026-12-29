"""Narrow boundary from frozen CUDA ranking to CPU witness replay.

Only directly inferred input values are serialized. There are no labels, archived
primary candidates, arrays of final scores or previous top-ten decisions.
"""
from pathlib import Path
from types import SimpleNamespace as State
import hashlib
import numpy as np

BASE=('leader','front','prior','initial','first','sort','measured','record','bio','guard','chem','drug')
DISTANCE=('distB','distC','distP23','distW')
PLAIN=('q','t','fp','article','broad','general')
PREFIXES=('molecular_graph','molecular_text','probability','input_smiles')
SCHEMA=set((*BASE,*DISTANCE,*PLAIN,*PREFIXES,'source'))

def hash_file(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def identity(x):
    return {name:{'sha256':digest(v),'dtype':v.dtype.str,'shape':list(v.shape)}for name,v in x.items()}

def unpack(x):
    from aigis.phase15.witness.history import Candidates
    assert set(x)==SCHEMA
    assert all(v.dtype.kind in 'fiubU'and not v.dtype.hasobject for v in x.values())
    assert all(np.isfinite(v).all()for v in x.values()if v.dtype.kind=='f')
    data=Candidates.build(x,cohort='23')
    n=len(data)
    assert n>0 and data.core.shape==(n,32)
    assert x['input_smiles'].dtype.kind=='U'and x['input_smiles'].shape==(n,)
    assert all(v.strip()for v in x['input_smiles'])
    assert x['molecular_graph'].shape==(n,2048)and x['molecular_text'].shape==(n,768)
    p=x['probability']
    assert p.shape==(n,3)and (p>=0).all()and (p<=1).all()
    np.testing.assert_allclose(p.sum(1),1.,atol=1.e-5)
    np.testing.assert_array_equal(p[:,1],data.article)
    return State(batch=data,smiles=x['input_smiles'].tolist(),graph=x['molecular_graph'],text=x['molecular_text'],prob=p)

class Outbound:
    """Receive exactly the data produced by stacked.Predictor._score."""
    def __init__(self,smiles):self.smiles=smiles
    def predict(self,batch,graph,language,*,supply,dose_solver,source):
        assert callable(supply)and callable(dose_solver)
        x={k:getattr(batch,k)for k in PLAIN}
        x.update({k:batch.raw[k]for k in (*BASE,'source')})
        x.update({k:batch.distance[k]for k in DISTANCE})
        x.update(molecular_graph=graph,molecular_text=language,input_smiles=np.array(self.smiles),probability=source)
        x={k:np.ascontiguousarray(v)for k,v in x.items()}
        z=unpack(x)
        for k,v in vars(batch).items():
            other=getattr(z.batch,k)
            if isinstance(v,dict):assert identity(other)==identity(v)
            else:
                assert v.dtype==other.dtype
                np.testing.assert_array_equal(v,other)
        assert z.smiles==self.smiles
        return x

def save(p,x):
    assert not p.exists()
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.part.npz')
    assert not temp.exists()
    with temp.open('xb')as f:np.savez_compressed(f,**x)
    with np.load(temp,allow_pickle=False)as archive:
        assert identity(dict(archive))==identity(x)
        unpack(dict(archive))
    temp.replace(p)
    return dict(file=hash_file(p),bytes=p.stat().st_size,arrays=identity(x),queries=len(x['fp']))

def restore(p,spec):
    assert hash_file(p)==spec['file']and p.stat().st_size==spec['bytes']
    with np.load(p,allow_pickle=False)as archive:x=dict(archive)
    assert identity(x)==spec['arrays']
    z=unpack(x)
    assert len(z.batch)==spec['queries']
    return z

def selfcheck():
    from aigis.phase15.witness.history import Candidates
    n=4;k=43;gen=np.random.default_rng(456291)
    original={name:gen.normal(size=n*k).astype('f')for name in BASE}
    original.update({name:gen.random(n).astype('f')for name in DISTANCE})
    prob=gen.dirichlet([1.,1.,1.],n).astype('f')
    original.update(q=np.repeat(np.arange(n,dtype='i4'),k),t=np.tile(np.arange(k,dtype='i2'),n),
        broad=np.tile(np.arange(10),(n,1)),general=np.tile(np.arange(10,20),(n,1)),article=prob[:,1],
        fp=gen.integers(0,256,(n,5,256),dtype='u1'),source=gen.integers(0,3,n*k,dtype='i2'))
    batch=Candidates.build(original,cohort='23')
    query=['fixture'+str(i)for i in range(n)]
    packed=Outbound(query).predict(batch,gen.normal(size=(n,2048)).astype('f'),gen.normal(size=(n,768)).astype('f'),
                            supply=len,dose_solver=len,source=prob)
    try:unpack(dict(packed,answer=np.ones(n)))
    except AssertionError:pass
    else:raise AssertionError('unexpected key accepted')
    print('roundtrip',n,len(packed),digest(packed['fp']))
if __name__=='__main__':selfcheck()
