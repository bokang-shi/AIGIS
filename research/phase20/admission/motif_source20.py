"""Load only the pinned historical structures and the development query chemistry."""
from types import SimpleNamespace as NS
from pathlib import Path
import os,sys,gc,time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from rdkit import rdBase
import admit20 as c
import motif20 as mo

PACKED='ff905892ea261e44cccb5c5fb82c73ccb8aec605f11f3cb9f3b52e06970e0123'
GUARD='32d65fd21a9cedb1b760e2a85361866205cf6cdbbbd7a414ecebcc73df75fedd'
WIDE='cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1'
EXTERNAL='53ec1b207b6bfb2b36a02c5bc8b576759719dbe1a79217fd91bb452c2166793e'
BASIS='43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'
COUNT=444182
ROOT=c.STORE/'motif_A'
CACHE=c.CACHE/'motif_A'
MODEL=c.MODEL/'motif_A'
FILES=mo.FILES+('motif_source20.py',)
def decode(src,idx):
    fields=c.read(src,'smiles_bytes','smiles_offset')
    raw=fields['smiles_bytes'];ptr=fields['smiles_offset']
    assert ptr[0]==0 and ptr[-1]==len(raw) and (np.diff(ptr)>0).all()
    assert idx.min()>=0 and idx.max()<len(ptr)-1 and len(np.unique(idx))==len(idx)
    return [raw[ptr[j]:ptr[j+1]].tobytes().decode('utf8')for j in idx]
def history():
    r=c.note(c.FORMER/'summary/skeleton/packed.json',PACKED)
    assert not r['held_observations']and r['counts']['forest']['graphs']==c.SIZE+COUNT
    table=c.read(c.pin(c.FORMER/'skeleton/index.npz',r['files']['index.npz']),
            'query','eligible','fold','ptr','bank','alias','who')
    v=NS(**table)
    assert not np.any(v.query==15874)and len(v.query)==c.SIZE and (np.diff(v.query)>0).all()
    assert len(v.eligible)==c.S and (np.diff(v.eligible)>0).all()
    assert set(v.fold)==set(range(4)) and v.query.shape==v.fold.shape
    assert len(v.bank)==COUNT and (np.diff(v.bank)>0).all()
    y=np.repeat(np.arange(2*c.S,dtype='i4'),np.diff(v.ptr))
    active=y%2==0
    key=v.who.astype('i8')*c.S+y//2
    assert len(key)==len(np.unique(key))==690817 and np.count_nonzero(active)==453763
    assert len(np.unique(y//2))==1920 and len(np.unique(v.who))==COUNT
    assert len(np.unique(v.alias))==443526
    original=c.read(c.pin(c.OLDIN/'profiles/late_inputs.npz',c.PROFILES),'q','fp','fold','eligible','address')
    c.eq(v.query,original['q']);c.eq(v.eligible,original['eligible']);c.eq(v.fold,original['fold'])
    aliases=c.read(c.pin(c.OLDIN/'profiles/density_guard.npz',GUARD),'late_aliases')['late_aliases']
    root=Path(os.environ['XVIII'])/'inputs/fixed'
    source=c.pin(root/'series_wide.npz',WIDE)
    compounds=c.read(source,'broad_index')['broad_index'][v.bank]
    assert compounds.min()>=0 and compounds.max()<658360
    addr=original['address']
    ordered=np.argsort(addr)
    pos=ordered[np.searchsorted(addr[ordered],compounds)]
    c.eq(addr[pos],compounds);c.eq(aliases[pos[v.who]],v.alias)
    fp0=np.load(c.pin(Path(os.environ['WORK'])/'phase17/input/measured.npy',BASIS),mmap_mode='r')
    fp=np.concatenate([original['fp'][:,0],fp0[compounds,0]])
    assert fp.shape==(COUNT+c.SIZE,256) and fp.dtype==np.uint8
    lines=decode(c.pin(root/'series_original.npz',EXTERNAL),v.query)+decode(source,v.bank)
    labels=dict(row=v.who.astype('i4'),target=(y//2).astype('i2'),active=active,
          alias=aliases[pos].astype('i4'),eligible=v.eligible,q=v.query,fold=v.fold)
    return NS(labels=labels,text=lines,fp=fp)

def boot(lib):
    global rep
    rep=mo.Representation(lib)
def process(t):
    p,strings,fp=t
    token,count=rep.apply(strings,fp)
    return p,token,count

def assemble(pilot):
    lib=mo.build(Path(os.environ['TMPDIR'])/'encoder')
    probe=mo.tests(mo.Representation(lib));c.log('MOTIF INVARIANCE',probe)
    r=history()
    select=np.arange(len(r.text))if not pilot else np.linspace(0,len(r.text)-1,4800,dtype=int)
    c.log('MOTIF REFERENCE',len(r.text),len(r.labels['row']),len(select),c.THREADS)
    n=len(select);shape=(n,4,mo.WIDTH)
    data=np.empty(shape,'u4');stats=np.empty((n,len(mo.NAMES)),'i4')
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=c.THREADS,initializer=boot,initargs=(str(lib),),
            mp_context=mp.get_context('spawn'))as pool:
        tasks=[]
        for i in range(0,n,384):
            keys=select[i:i+384]
            tasks.append(pool.submit(process,(i,[r.text[j]for j in keys],r.fp[keys])))
        for idx,task in enumerate(tasks):
            loc,part,amount=task.result()
            if loc!=idx*384:raise ValueError('unrecognized row')
            sl=slice(loc,loc+len(part));data[sl]=part;stats[sl]=amount
            tasks[idx]=None
            if (idx+1)%100==0:c.log('MOTIF PROGRESS',sl.stop,n,round((time.monotonic()-started)*n/sl.stop,2))
    elapsed=time.monotonic()-started
    occ=(data>0).sum(2)
    info=dict(elapsed=elapsed,pilot=pilot,examples=n,statistics=stats.sum(0).tolist(),
        retained=occ.sum(0).tolist(),changed=int(np.sum(np.any(data[:,1]!=data[:,2],1))),
        empty=int(np.count_nonzero(occ[:,1]==0)),cut=np.sum(stats[:,[1,3,4,5]]>mo.WIDTH,0).tolist())
    c.log('MOTIF PACKING',info)
    if pilot:return
    tags={}
    for j,name in enumerate(mo.CHANNELS):
        a=np.ascontiguousarray(data[:,j])
        tags[name]=c.write(CACHE/(name+'.npy'),lambda stream:np.save(stream,a,allow_pickle=False))
        c.eq(a,np.load(CACHE/(name+'.npy'),mmap_mode='r'))
    input_pin=c.store(ROOT/'source.npz',r.labels)
    summary=c.store(ROOT/'audit.npz',dict(statistics=stats,retained=occ.astype('i2')))
    key=c.save(ROOT/'source.json',dict(source=c.code(FILES),historical=PACKED,guards=[GUARD,WIDE,EXTERNAL,BASIS],
        assessment=False,old_chemistry=c.PROFILES,labels=input_pin,token=tags,audit=summary,report=info,
        checks=probe,version=rdBase.rdkitVersion,query=c.sig(r.labels['q']),axis=c.sig(r.labels['eligible'])))
    c.log('MOTIF SOURCE',key)
if __name__=='__main__':
    assert sys.argv[1]in('full','probe')
    assemble(sys.argv[1]=='probe')
