"""Original held-recipient alignment. Strict dated assay intersection before any fit."""
from pathlib import Path
from types import SimpleNamespace as NS
import os,sys,tempfile,subprocess
import ctypes as ct
import numpy as np
from scipy.linalg import cholesky,solve_triangular
import family_kernel20 as bio
from family_kernel20 import cohort
import reliability20 as dated
from reliability20 import c
HISTORY='47fb2dc320c68b437be873dc5fafbec797a9cf9d29c85027571f7e6031e476f9'
EVIDENCE='1c50ee3d5ba4e02409d33687915f94c4af6f43ee0682829e2ed04da250ecde0b'
HOME=c.STORE/'tensor_A'
WEIGHTS=c.MODEL/'tensor_A'
CACHE=c.CACHE/'tensor_A'
FILES=dated.FILES+bio.FILES+('excess20.cpp','TENSOR.md','tensor20.cpp','tensor_source20.py')
REGIMES=tuple(cohort.label(name,j)for name,j in cohort.ORDER)+('all',)
N=256
RANDOM=1451061
def setup():
    h,x=bio.records()
    prior=c.note(bio.ROOT/'evidence.json',EVIDENCE)
    if prior['source']!=c.code(bio.FILES)or prior['assessment']or prior['signs']or prior['folds']!=bio.REG:
        raise ValueError('protein source')
    data=c.read(c.pin(bio.ROOT/'evidence.npz',prior['data']))
    c.eq(data['axis'],x['target'])
    assert prior['terms']=={k:c.sig(v)for k,v in data.items()}
    d=c.note(dated.ROOT/'registry.json',HISTORY)
    if d['files']!=c.code(dated.FILES)or d['labels_opened']or d['summary']['dates'][-1]>2023:
        raise ValueError('evidence date or labels')
    source=c.pin(dated.ROOT/'registry.npz',d['roles'])
    primary=c.read(source,'eligible','ligand','ptr','target','depth','alias')
    if not all(c.sig(v)==d['fields'][k]for k,v in primary.items()):raise ValueError('measured records')
    c.eq(primary['eligible'],x['target'])
    meta=c.note(cohort.mo.ROOT/'source.json',cohort.MOLECULE)
    assert not meta['assessment']and meta['source']==c.code(cohort.mo.FILES)
    official=c.pin(cohort.mo.ROOT/'source.npz',meta['labels'])
    shape=c.read(official,'q','target','eligible','row','alias')
    c.eq(shape['q'],x['q']);c.eq(shape['eligible'],x['target'])
    s=c.note(c.FORMER/'summary/skeleton/packed.json',cohort.mo.source.PACKED)
    batch=c.read(c.pin(c.FORMER/'skeleton/index.npz',s['files']['index.npz']),'bank')['bank']
    ref=c.pin(Path(os.environ['XVIII'])/'inputs/fixed/series_wide.npz',dated.WIDE)
    compounds=c.read(ref,'broad_index')['broad_index'][batch]
    assert (np.diff(compounds)>0).all() and len(compounds)==len(shape['alias'])
    rows=np.repeat(np.arange(len(primary['ligand'])),primary['depth'])
    c.eq(np.diff(primary['ptr']),primary['depth'])
    key=primary['ligand'][rows].astype('i8')*c.S+primary['target']
    alternate=compounds[shape['row']].astype('i8')*c.S+shape['target']
    same,left,right=np.intersect1d(key,alternate,assume_unique=True,return_indices=True)
    if not (np.diff(key)>0).all()or len(np.unique(alternate))!=len(alternate):
        raise ValueError('nonunique measurements')
    c.log('TENSOR INTERSECTION',len(key),len(alternate),len(same))
    # This carrier mask begins with all original pairs. The 689,856
    # consensus addresses from the interval operator are a later reduction.
    assert len(same)>600000 and len(key)==684959 and len(alternate)==690817
    dpos=rows[left];mpos=shape['row'][right]
    c.eq(primary['ligand'][dpos],compounds[mpos]);c.eq(primary['target'][left],shape['target'][right])
    return NS(h=h,s=x,bank=primary,scope=shape,rows=dpos,prior=mpos,ligands=compounds,
              i=left,j=right,keys=same,signed=source,ordinary=official,report=d,
              images=data,names=tuple(prior['names']))
def select(a,tag):
    if tag=='all':
        keep=np.ones(len(a.scope['alias']),bool)
        held=np.zeros(c.S,bool)
        legal=np.ones(c.S,bool)
    else:
        test=a.h['checks'][tag]
        keep=a.s['keep_'+tag]
        if c.sig(keep)!=test['digest']:raise ValueError('mask signature')
        held=a.s[test['regime']]==test['fold']
        legal=a.s['scored']&~held
    subset=keep[a.prior]
    # Propagate unavailability to dated-archive chemistry aliases too.
    group=a.bank['alias'][a.rows]
    blocked=np.unique(group[~subset])
    approved=subset & ~np.isin(group,blocked)
    if np.any(~legal[a.bank['target'][a.i[approved]]]):raise ValueError('non-donor')
    if np.intersect1d(a.scope['alias'][a.prior[approved]],a.scope['alias'][~keep]).size:
        raise ValueError('identity overlap')
    if np.any(np.isin(group[approved],blocked)):raise ValueError('historical overlap')
    target=a.bank['target'][a.i[approved]]
    donor,adress=np.unique(target,return_inverse=True)
    if held[donor].any():raise ValueError('held target as donor')
    if tag.startswith('family')and np.intersect1d(a.s['component'][donor],a.s['component'][held]).size:
        raise ValueError('held family overlap')
    # Read only the retained C/P signs after all identity and cohort checks.
    with np.load(a.signed,allow_pickle=False)as z, np.load(a.ordinary,allow_pickle=False)as old:
        measured=z['y'][a.i[approved]]
        prior=old['active'][a.j[approved]]
    if not np.isin(measured,[-1,1]).all()or not np.array_equal(measured>0,prior):
        raise ValueError(('signed intersection',len(measured),np.sum((measured>0)!=prior)))
    train,row=np.unique(a.rows[approved],return_inverse=True)
    # The two alias schemes can differ in granularity. Use the smaller permitted mass per address.
    _,idx,n=np.unique(a.bank['alias'][train],return_inverse=True,return_counts=True)
    first=np.unique(a.rows[approved],return_index=True)[1]
    _,other,m=np.unique(a.scope['alias'][a.prior[approved][first]],return_inverse=True,return_counts=True)
    weight=1./np.maximum(n[idx.ravel()],m[other.ravel()])
    report=dict(tag=tag,held=int(held.sum()),overlap=len(a.i),eligible=int(subset.sum()),
         historical_disjoint=int(approved.sum()),ligands=len(train),donors=len(donor),active=int(prior.sum()),
         weak=int((~prior).sum()),weight=round(float(weight.sum()),3),address=c.sig(a.keys[approved]),
         outcome=c.sig(measured),held_axis=c.sig(held))
    c.log('TENSOR ROSTER',tag,len(train),len(donor),int(approved.sum()),int(prior.sum()))
    return NS(mask=held,scope=legal,donors=donor,t=adress.ravel(),q=row.ravel(),ligands=a.bank['ligand'][train],
           w=weight,alias=idx.ravel(),active=prior,tag=tag,report=report)
def pointer(z,k):
    if not z.flags.c_contiguous or z.dtype!=np.dtype(k):raise ValueError(('buffer',z.shape,z.dtype))
    return ct.c_void_p(z.ctypes.data)
class Engine:
    def __init__(self,threads):
        self.tmp=tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR'))
        path=Path(self.tmp.name)/'tensor.so'
        self.cmd=['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-fopenmp','-fPIC','-shared']
        subprocess.run([*self.cmd,str(c.HERE/'tensor20.cpp'),'-o',str(path)],check=True)
        lib=ct.CDLL(str(path))
        lib.tensor20.restype=None;lib.block20.restype=None
        self.lib=lib;self.threads=threads
    def gram(self,x,z):
        assert x.shape[1:]==z.shape[1:]==(5,256)
        out=np.empty((len(x),len(z)),'d')
        self.lib.tensor20(self.threads,len(x),len(z),pointer(x,'u1'),pointer(z,'u1'),pointer(out,'d'))
        return out
    def multiply(self,p,x,reverse=False):
        n,d=x.shape
        assert p.shape==(n,d,d)
        x=np.ascontiguousarray(x)
        result=np.empty_like(x,order='C')
        self.lib.block20(self.threads,n,d,int(reverse),pointer(p,'d'),pointer(x,'d'),pointer(result,'d'))
        return result
def molecules(a):
    h=dated.audit.inputs()
    c.eq(a.s['q'],h['q']);c.eq(a.s['target'],h['eligible'])
    assert len(h['q'])==c.SIZE and 15874 not in h['q']
    return NS(earlier=dated.audit.prints(),fresh=h['fp'])
def kernel(engine,a,b,inputs):
    rng=np.random.default_rng(RANDOM)
    order=rng.permutation(len(b.ligands))
    subset=np.unique(b.alias[order],return_index=True)[1]
    locations=order[rng.choice(subset,N,replace=False)]
    anchors=np.ascontiguousarray(inputs.earlier[b.ligands[locations]])
    k=engine.gram(anchors,anchors)
    c.eq(k,k.T)
    low=cholesky(k+.02*np.eye(N),lower=True,check_finite=False)
    test=inputs.fresh[[3,7,1,3]]
    manual=np.zeros((len(test),8),'d')
    for j in range(5):
        u=test[:,None,j];r=anchors[None,:8,j]
        overlap=np.unpackbits(u&r,axis=2).sum(2)
        extent=np.unpackbits(u|r,axis=2).sum(2)
        manual+=(1+(j==0))*overlap/np.maximum(1,extent)
    np.testing.assert_allclose(engine.gram(test,anchors)[:,:8],manual/6.,rtol=1.e-13)
    def apply(fp,idx):
        value=np.empty((len(idx),N),'d')
        for start in range(0,len(idx),16384):
            rows=idx[start:start+16384]
            z=engine.gram(np.ascontiguousarray(fp[rows]),anchors)
            value[start:start+len(rows)]=solve_triangular(low,z.T,lower=True,check_finite=False).T
        return value
    x=apply(inputs.earlier,b.ligands)
    mu=b.w@x/b.w.sum()
    x-=mu
    z=apply(inputs.fresh,np.arange(c.SIZE))-mu
    check=apply(inputs.fresh,np.array([3,7,1,3]))-mu
    np.testing.assert_allclose(check,z[[3,7,1,3]],atol=2.e-12)
    # Scale both sets with a constant estimated on the retained chemistry.
    scale=np.sqrt(b.w@np.einsum('ij,ij->i',x,x)/b.w.sum())
    assert .02<scale<1.
    x/=scale;z/=scale
    return NS(x=x,z=z,mu=mu,low=low,scale=scale,anchors=anchors,locations=locations,
        protocol=dict(scale=scale,landmark=c.sig(b.ligands[locations]),represented=c.sig(anchors),
                      profile=c.sig(x),fresh=c.sig(z)))

