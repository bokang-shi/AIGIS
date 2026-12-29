"""Precompute the finite, history-only comparison library for the proposal layer.

No development activations, roster, assay labels or addresses are loaded.
Rows are B/C/P23 and W, as in Phase XVII's original all-history projection.
The historical comparator is retrospective. It is not an earlier cutoff.
"""
from pathlib import Path
import gc
import json
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from contract20 import need, check, durable, sha

VIEWS='8f59306e322973e11c92a8b37b3b3ab9dba7e19351f170eea310a2a6e2fcecef'
MATRIX='43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'
BROAD='8f5d06ca013af21d19dd449e20e0b6312dc8865469db5af20c92e1a8008a0924'
REGISTRY='483f20daf10499ca4730b64947d4df2d3ba8afe4f73f596230546297b54a6e91'
INDEX='2ebda1ffe99d1f97d694d13f05ed4beb4098c236d5ecae39c49d9219c1286986'
CATALOGUE='ac43e52d0b7d3bb5333cc9f14018ae96e1a656adf691f88028c7dd16128f2862'
CACHE='25334fe963053674978c0d2c2dea5778d01bf364c7fb0cd0e509b3637d94e895'
INFERENCE='86bea750925383258f04f7b08e452776395aa1e5ff61b97be0ff519e3a5c6704'
LANGUAGE='affb62e89b5e3f14446dc8e47c7646df61fe9903acc4da72634972c0ad0abb2b'
SOURCE={
    'phase15/molecular/assets.py':'2bc15b53cb78858aa8ca213feeff5b0870452f741093bc0aeb8f448321b7a6b1',
    'phase15/molecular/evidence.py':'d3b81a47658d6be8909e82c543fd13b93db0fcd926615ff9bf452dd135eafc69',
    'phase15/molecular/training_data.py':'6a69397bf85626562b954afa43983e981d60e4f32d81504637fd29af57f8854d',
    'phase16/molecular_views.py':'7ed849e3645b7ce6718b89bd8d3bbe611c8c39cbf0a1de2457819cf921391ff9',
    'phase17/ensemble.py':'b4f9dab502da2bf76130642822355804eeddbbfbc1aaae046ee90265e3385ed4',
}
N=1401655
SPLIT=658360
WIDTH=2637
SEED=1371


def open_bank(assets):
    """Check independent identity anchors for measured, broad and target order."""
    from aigis.phase15.molecular.training_data import Registry
    check(assets.mol/'mapping.npz',REGISTRY)
    check(assets.w_graph/'observations.npz',INDEX)
    check(assets.catalogue,CATALOGUE)
    reg=Registry.load(assets)
    need(reg.n==N and reg.split==SPLIT,'Wrong historical population')
    return reg


def vectors(assets, registry, source):
    # Every learned graph/sequence feature read by the reference projection.
    manifest=check(source/'phase15/configs/inference.json',INFERENCE,lf=True)
    roster={r['path']:r for r in json.loads(manifest.read_text())['files']}
    exposed=[assets.graph/'encoded/layer6.npy']
    for part in np.unique(registry.measured['pat']//2048):
        exposed.append(assets.vectors/f'{int(part)*2048:06d}.npz')
    need(len(exposed)==120,'Inconsistent patent blocks')
    for path in exposed:
        label=path.relative_to(assets.root).as_posix()
        r=roster[label]
        need(path.stat().st_size==r['bytes'],'Wrong molecular bank size')
        check(path,r['sha256'])
    check(assets.language/'extension/layer11.npy',LANGUAGE)


def present(x):
    flags=torch.empty(len(x),device=x.device,dtype=torch.bool)
    for part in range(0,len(x),4096):
        block=x[part:part+4096]
        need(bool(torch.isfinite(block).all()),'Nonfinite representation')
        flags[part:part+len(block)]=block.ne(0.).any(1)
    return flags


def centres(x, present=None):
    rows=torch.as_tensor(np.random.default_rng(SEED).choice(N,36000,False),device=x.device)
    if present is not None:
        rows=rows[present[rows]]
    mu=x[rows].float().mean(0)
    for i in range(0,len(x),4096):
        sl=slice(i,i+4096)
        z=F.normalize(x[sl].float()-mu,dim=-1)
        if present is not None:
            z[~present[sl]]=0.
        x[sl]=z
    return mu


def save(path, value):
    output=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=tuple(value.shape))
    for i in range(0,len(value),8192):
        sl=slice(i,i+8192)
        output[sl]=value[sl].cpu().numpy()
    output.flush()
    del output
    return sha(path)


@torch.inference_mode()
def main():
    start=time.monotonic()
    def event(*msg):
        print('REFERENCE',round(time.monotonic()-start,3),*msg,flush=True)
    need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'Require BF16 CUDA')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    root=Path(os.environ['WORK'])
    raw=root/'phase17/input'
    folder=Path(os.environ['LAST'])/'source/src'
    for rel,digest in SOURCE.items():check(folder/'aigis'/rel,digest,lf=True)
    sys.path.insert(0,str(folder))
    from aigis.phase15.molecular.assets import Assets
    from aigis.phase15.molecular.evidence import measured_graphs
    from aigis.phase15.molecular.training_data import _store, _measured_ids, _language
    from aigis.phase15.molecular.precompute import open_cache
    from aigis.phase17.ensemble import network
    out=Path(os.environ['RUN'])/'results/native'/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']
    out.mkdir(parents=True,exist_ok=False)
    a=Assets(root/'resources')
    registry=open_bank(a)
    vectors(a,registry,folder/'aigis')
    cache=raw/'graph_cache'
    check(cache/'manifest.json',CACHE)
    check(raw/'views_6523.pt',VIEWS)
    dev=torch.device('cuda:0')
    net=network(raw/'views_6523.pt',dev)
    event('Initialized',N,net.c['latent'])
    fp=torch.empty((N,5,256),device=dev,dtype=torch.uint8)
    for base,end,name,pin in ((0,SPLIT,'measured.npy',MATRIX),(SPLIT,N,'broad.npy',BROAD)):
        src=np.load(check(raw/name,pin),mmap_mode='r')
        need(src.shape==(end-base,5,256) and src.dtype==np.uint8,'Wrong chemistry')
        for j in range(0,len(src),4096):
            _store(fp,slice(base+j,min(base+j+4096,end)),src[j:j+4096].copy())
        del src
    graph=torch.zeros((N,2048),device=dev,dtype=torch.float16)
    measured=registry.measured
    for ids,block in measured_graphs(a,measured,_measured_ids(measured)):
        _store(graph,ids,block)
    broad=open_cache(a,cache)
    for j in range(0,len(broad),2048):
        _store(graph,slice(SPLIT+j,min(SPLIT+j+2048,N)),broad[j:j+2048].copy())
    del broad
    text=torch.zeros((SPLIT+1,768),device=dev,dtype=torch.float32)
    _language(a,measured,text[:SPLIT])
    gp=present(graph)
    tp=present(text)
    need(not tp[-1],'Broad rows cannot have language activations')
    event('Donor vectors',int(gp.sum()),int(tp.sum()))
    common=torch.empty((N,net.c['latent']),device=dev,dtype=torch.float16)
    for i in range(0,N,1152):
        ix=torch.arange(i,min(i+1152,N),device=dev)
        ti=ix.clamp_max(SPLIT)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            common[ix]=net.encode_views(fp[ix],graph[ix],gp[ix],text[ti],tp[ti])[0].half()
        if i%(1152*200)==0:
            event('Projecting',i)
    need(bool(present(common).all()),'Missing representation')
    del text,fp,net
    gc.collect()
    mc=centres(common)
    mg=centres(graph,gp)
    hashes={}
    for key,value in [('learn',common),('graph',graph)]:
        file=key+'.npy'
        hashes[file]=save(out/file,value)
        event('Saved',file,hashes[file])
    with (out/'centres.npz').open('xb')as f:
        np.savez(f,learn=mc.cpu().numpy(),graph=mg.cpu().numpy())
    hashes['centres.npz']=sha(out/'centres.npz')
    note=dict(population=N,split=SPLIT,events=len(registry.records()),queries=0,targets=WIDTH,
              labels='historical registry only',development_vectors=False,
              measured=MATRIX,broad=BROAD,settings='high matmul, bfloat16 projection, half storage',
              training=VIEWS,inputs=SOURCE,graph_present=int(gp.sum()),language_present=int(tp.sum()),
              source=sha(__file__),width=int(common.shape[1]),outputs=hashes,
              peak_vram=int(torch.cuda.max_memory_allocated()),torch=str(torch.__version__),
              cuda=torch.cuda.get_device_name(),seconds=round(time.monotonic()-start,4))
    durable(out/'summary.json',note)
    event('Sealed',sha(out/'summary.json'))


if __name__=='__main__':main()
