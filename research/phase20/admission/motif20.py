"""Canonical local counts and heavy-atom triples. No lookup of a query address."""
from pathlib import Path
import ctypes as ct
import os,subprocess,tempfile,shutil,zlib
import numpy as np
from rdkit import Chem,rdBase
from rdkit.Chem import rdFingerprintGenerator as fg,rdMolDescriptors as md
import admit20 as c

MORGAN=fg.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
WIDTH=256
CHANNELS=('morgan','typed','rotated','topology')
NAMES=('atoms','local','triples','typed','rotated','topology','moveable','changed','numerical')
FILES=('motif20.py','motif20.cpp','admit20.py','MOTIF.md')

def build(directory):
    root=Path(directory)
    root.mkdir(exist_ok=True,parents=True)
    dst=root/'chemical.so'
    src=c.HERE/'motif20.cpp'
    cmd=[shutil.which('g++')or'g++','-O3','-std=c++17','-fPIC','-shared',str(src),'-o',str(dst)]
    subprocess.run(cmd,check=True)
    return dst

def descriptors(m,seed):
    n=m.GetNumAtoms()
    feature=md.GetFeatureInvariants(m)
    codes=np.zeros((3,n),'u2')
    # Per-atom class distinguishes carbon, nitrogen, oxygen, sulfur,
    # phosphorus, halogens and other elements. Functional labels use the
    # library's default feature invariants. Preserve degree and ring bin.
    for j,a in enumerate(m.GetAtoms()):
        z=a.GetAtomicNum()
        token={6:1,7:2,8:3,16:4,15:5,9:6,17:6,35:6,53:6}.get(z,7)
        d=min(a.GetDegree(),7)+8*int(a.IsInRing())
        val=int(feature[j])
        if not 0<=val<=63:raise ArithmeticError(('feature flag',val))
        codes[2,j]=d
        codes[0,j]=d+16*token+128*val
    codes[1]=codes[0]
    mobile=0
    for d in np.unique(codes[2]):
        indices=np.flatnonzero(codes[2]==d)
        if len(indices)<=1:continue
        mobile+=len(indices)
        offset=1+((seed+17713*int(d))%(len(indices)-1))
        codes[1,indices]=codes[0,np.roll(indices,offset)]
    if not np.array_equal(np.sort(codes[0]),np.sort(codes[1])):raise ValueError('scramble')
    return codes,mobile,int(np.count_nonzero(codes[0]!=codes[1]))
def counts(x):
    # Use both halves of the 32-bit key before projection onto 16 bits.
    a=MORGAN.GetSparseCountFingerprint(x).GetNonzeroElements()
    values={}
    for token,count in a.items():
        i=(token^(token>>16))&65535
        values[i]=values.get(i,0)+count
    if not values:raise ValueError('no atom environments')
    chosen=sorted(values,key=lambda k:(-values[k],k))[:WIDTH]
    picks=np.asarray([int(i)+(min(values[i],65535)<<16)for i in sorted(chosen)],'u4')
    return picks,len(values)
def checked(text,expected):
    molecule=Chem.MolFromSmiles(str(text))
    if molecule is None or molecule.GetNumHeavyAtoms()==0:raise ValueError('unavailable historical graph')
    if expected is not None:
        fp=np.packbits(MORGAN.GetFingerprintAsNumPy(molecule),bitorder='little')
        if fp.tobytes()!=expected:raise ValueError('different registered identity')
    if molecule.GetNumHeavyAtoms()!=molecule.GetNumAtoms():
        molecule=Chem.RemoveAllHs(molecule,sanitize=False)
        molecule.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(molecule)
    source=Chem.MolToSmiles(molecule,isomericSmiles=True,canonical=True)
    canonical=Chem.MolFromSmiles(source)
    if canonical is None or canonical.GetNumHeavyAtoms()!=molecule.GetNumAtoms():
        raise ValueError('cannot canonically order heavy atoms')
    return canonical,zlib.crc32(source.encode())
class Representation:
    def __init__(self,dll=None):
        if dll is None:
            with tempfile.TemporaryDirectory()as td:
                self.lib=ct.CDLL(str(build(td)))
        else:self.lib=ct.CDLL(str(dll))
        self.lib.encode.argtypes=(ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p)
        self.lib.encode.restype=ct.c_int
    def one(self,text,expected=None):
        molecule,seed=checked(text,expected)
        n=molecule.GetNumAtoms()
        table=np.zeros((len(CHANNELS),WIDTH),'u4')
        local,initial=counts(molecule);table[0,:len(local)]=local
        dist=np.ascontiguousarray(np.minimum(99,Chem.GetDistanceMatrix(molecule)),dtype='u1')
        code,moved,changed=descriptors(molecule,seed)
        stats=np.zeros(4,'i4')
        rc=self.lib.encode(n,dist.ctypes.data,code.ctypes.data,WIDTH,table[1:].ctypes.data,stats.ctypes.data)
        if rc!=0:raise RuntimeError(('triples',rc,n))
        if stats[3]==0 and table[1:].any():raise ValueError('empty support')
        if stats[3]<=65535:
            full=stats[:3]<=WIDTH
            available=(table[1:]>>16).sum(1)
            if not np.all(available[full]==stats[3]):raise ArithmeticError('triple count')
        return table,np.asarray([n,initial,stats[3],*stats[:3],moved,changed,seed%32768],'i4')
    def apply(self,strings,expected):
        if len(expected)!=len(strings):raise ValueError('incompatible fingerprint count')
        with rdBase.BlockLogs():
            piece=[self.one(s,f.tobytes())for s,f in zip(strings,expected)]
        return np.stack([v for v,_ in piece]),np.stack([z for _,z in piece])
def tests(rep):
    # Statistical features only. These existing simple graph fixtures verify
    # numbering invariance, short and disconnected inputs, and rotation masks.
    rows=('CC','CCCCCCCC','n1ccccc1C(=O)N','CCO.CCN','OC1CCC(CC1)CN','O=C(O)Cc1ccccc1')
    for text in rows:
        token,score=rep.one(text)
        m=Chem.MolFromSmiles(text)
        rev=Chem.RenumberAtoms(m,list(range(m.GetNumAtoms()))[::-1])
        other,b=rep.one(Chem.MolToSmiles(rev,canonical=False))
        c.eq(token,other);c.eq(score,b)
        if text=='CCCCCCCC':assert score[2]==20
        if text=='CCO.CCN':assert score[2]==0
    return dict(rows=len(rows),version=rdBase.rdkitVersion)

