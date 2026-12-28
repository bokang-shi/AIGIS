"""Shared, label-free interface for the native molecular and panel services.

An emitted prefix contains only fields directly inferred from one request. The
held role selects trained models; it never selects a molecule in an archive.
"""
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional
import hashlib,sys,json,os
import numpy as np

SERIALIZER='abceca7d48c1aa3bfdca7f69ce37f060137eabd1ed3eb419a7e2108f604da40f'
BLOCKS='4054a168a959dfc33644b28cad22f305f0ff58c318bd77af65bfd5f87017cec4'
ORDER='a2f237ef4159abd2904beaefac966c257dd161c9528797c083c22ebd2f765995'
FILE='86bea750925383258f04f7b08e452776395aa1e5ff61b97be0ff519e3a5c6704'
META='25334fe963053674978c0d2c2dea5778d01bf364c7fb0cd0e509b3637d94e895'
PRIOR_STAMP='9b7afb204f8fbe698474ac3dc2f0ba8616674ebec8d789547d43656e37181d8d'
PROTOCOL='native-prepanel-v1'
def need(ok,why):
    if not ok:raise ValueError(why)
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canonical_json(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False)
def ident(obj):
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()
def check(path,pin,*,lf=False):
    p=Path(path)
    if lf:
        got=hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    else:got=sha(p)
    need(got==pin,'Hash mismatch for '+p.name)
    return p
def durable(path,obj):
    tmp=path.with_suffix('.part.json')
    need(not path.exists() and not tmp.exists(),'A sealed or unfinished record already exists')
    with tmp.open('x',encoding='utf8')as f:
        json.dump(obj,f,indent=1,sort_keys=True,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def legacy_module(name,pin):
    import importlib
    src=Path(__file__).resolve().parents[1]
    opts=[src/'independent',src.parent/'phase19_2026-12-26/independent']
    path=next((d for d in opts if (d/(name+'.py')).is_file()),None)
    if path is None:raise ImportError('Missing research module '+name)
    check(path/(name+'.py'),pin,lf=True)
    sys.path.insert(0,str(path))
    mod=importlib.import_module(name)
    need(Path(mod.__file__).resolve().parent==path,'Ambiguous research module '+name)
    return mod
codec=legacy_module('raw_packet19',SERIALIZER)

@dataclass(frozen=True)
class Config:
    assets: str
    source: str
    native: str
    graph_cache: str
    nomination_python: str
    threads: int=3
    mode: str='frozen'
    fold: Optional[int]=None
    resource_stamp: Optional[str]=None
    python_extra: tuple=()
    verification: str='stamp'
    device: str='cuda:0'
    def __post_init__(self):
        need(self.mode in ('frozen','held'),'Use frozen or held')
        need((self.mode=='frozen'and self.fold is None)or
             (self.mode=='held'and type(self.fold)is int and 0<=self.fold<4),
             'Only held scoring requires a training-fold exclusion in 0..3')
        need(type(self.threads)is int and 0<self.threads<=64,'Invalid worker count')
        need(self.verification in ('full','stamp'),'verification must be full or stamp')
        object.__setattr__(self,'python_extra',tuple(self.python_extra))
    @classmethod
    def read(cls,path):
        return cls(**json.loads(Path(path).read_text(encoding='utf8')))
    def role(self,role):
        return replace(self,mode='frozen'if role is None else 'held',fold=role)
    def path(self,key):
        return Path(getattr(self,key)).expanduser().resolve(strict=True)
    def install(self):
        src=self.path('source')
        sys.path.insert(0,str(src))
        for dep in self.python_extra:
            p=str(Path(dep).resolve(strict=True))
            if p not in sys.path:sys.path.append(p)
    def verify(self):
        src=self.path('source')
        root=self.path('assets')
        bank=self.path('graph_cache')
        reader=self.path('nomination_python')
        lib=self.path('native')
        pack=json.loads(check(src/'aigis/phase15/configs/inference.json',FILE,lf=True).read_text())
        need(pack['role']=='inference'and len(pack['files'])==870,'Wrong input manifest')
        check(src/'aigis/phase17/stacked.py',ORDER,lf=True)
        cache=json.loads(check(bank/'manifest.json',META).read_text())
        fp=bank/'w_graph.npy'
        st=fp.stat()
        need(st.st_size==6089072768,'Wrong W bank length')
        all_stat={};total=0
        for row in pack['files']:
            name=row['path']
            path=(root/name).resolve(strict=True)
            need(path.is_relative_to(root)and name not in all_stat,'Unsafe or duplicate input')
            stat=path.stat()
            need(stat.st_size==row['bytes'],'Wrong input size for '+path.name)
            total+=stat.st_size
            all_stat[name]=[stat.st_size,stat.st_mtime_ns]
            if self.verification=='full':check(path,row['sha256'])
        need(total==10187570480,'Unexpected archive size')
        if self.verification=='full':
            check(fp,cache['sha256'])
        else:
            valid=json.loads(check(self.path('resource_stamp'),PRIOR_STAMP).read_text())
            need(valid['verification']==ident(all_stat),'Asset timestamps have changed. Use full integrity verification.')
            need(valid['modified']==st.st_mtime_ns and valid['cache']==cache['sha256'],'W cache changed')
            check(reader,valid['nomination_runtime'])
            for name,h in valid['native'].items():check(lib/name,h)
            for name,h in valid['code'].items():check(src/name,h)
        return dict(manifest=FILE,order=ORDER,cache=cache['sha256'],receipt=self.verification,
                    files=len(all_stat),bytes=total)

def inputs(values):
    from aigis._molecule import clean_smiles
    from rdkit import Chem
    items=[values]if isinstance(values,str)else values
    need(isinstance(items,(list,tuple))and items,'Provide SMILES or a nonempty list of SMILES')
    texts=[]
    for i,v in enumerate(items):
        text=clean_smiles(v)
        mol=Chem.MolFromSmiles(text)
        need(mol is not None and mol.GetNumAtoms()>0,f'Invalid molecular input at position {i}')
        texts.append(text)
    return texts

def select(packet,indices):
    """Reindex query-local fields, correctly handling ragged tables and repeated inputs."""
    ix=np.asarray(indices)
    n=len(packet['fp'])
    need(ix.dtype.kind in 'iu'and ix.ndim==1 and ix.size>0 and ix.min()>=0 and ix.max()<n,'Bad indices')
    q=packet['q']
    lo,hi=np.searchsorted(q,ix),np.searchsorted(q,ix+1)
    c=np.concatenate([np.arange(i,j)for i,j in zip(lo,hi)])
    out={k:v[c if k in (*codec.BASE,'source','t')else ix]for k,v in packet.items()if k!='q'}
    out['q']=np.repeat(np.arange(len(ix),dtype='i4'),hi-lo)
    return out

def combine(parts):
    need(parts and all(set(x)==codec.SCHEMA for x in parts),'Unrecognized pre-panel packet')
    n=0;rows=[]
    for part in parts:
        rows.append(part['q']+n)
        n+=len(part['fp'])
    out={k:np.concatenate([p[k]for p in parts])for k in codec.SCHEMA if k!='q'}
    out['q']=np.concatenate(rows).astype('i4',copy=False)
    return out

def read_request(folder):
    folder=Path(folder)
    info=json.loads((folder/'request.json').read_text())
    need(info['protocol']==PROTOCOL and info['manifest']==FILE,'Wrong native packet protocol')
    need(info['mode'] in ('frozen','held'),'Invalid role')
    fold=info['fold']
    need((info['mode']=='frozen'and fold is None)or
         (info['mode']=='held'and type(fold)is int and fold in range(4)),'Invalid omission role')
    need(info['count']>0 and info['count']==info['packet']['queries'],'Inconsistent query count')
    with np.load(check(folder/'input.npz',info['packet']['file']),allow_pickle=False)as z:data=dict(z)
    need(codec.identity(data)==info['packet']['arrays']and set(data)==codec.SCHEMA,'Input envelope mismatch')
    need(info['count']==len(data['fp']),'Input count mismatch')
    return data,info

