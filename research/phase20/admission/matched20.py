"""Historical co-measurement contract for the fixed 2,117-protein catalogue."""
import os,sys,time
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import admit20 as c
import curve20 as cv

EVENTS='e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'
SRC=('admit20.py','curve20.py','matched20.py','MATCHED.md')
BASE=c.STORE/'matched_A'
def inputs():
    root=(c.OLDIN if c.REMOTE else c.LOCAL)/'profiles/late_inputs.npz'
    return c.read(c.pin(root,c.PROFILES),'address','target','ptr','eligible','roles','fp','q','fold')
def prints():
    name=(Path(os.environ['WORK'])/'phase17/input/measured.npy' if c.REMOTE else
             c.XX.parent/'phase16_2026-12-20/core/molecular/packed.npy')
    z=np.load(c.pin(name,cv.SIGNED[0]),mmap_mode='r')
    assert z.dtype==np.uint8 and z.shape==(cv.CP,5,256)
    return z
def clashes(query,bank,idx):
    assert bank.ndim==query.ndim==3 and bank.shape[1:]==query.shape[1:]==(5,256)
    def pack(x):
        return np.ascontiguousarray(x).view('V256').ravel()
    hits=np.zeros((len(idx),5),bool)
    for k in range(5):
        q=query[:,k];keys=np.unique(pack(q[q.any(1)]))
        for i in range(0,len(idx),16384):
            sl=slice(i,i+16384)
            v=pack(bank[idx[sl],k])
            j=np.searchsorted(keys,v).clip(0,len(keys)-1)
            hits[sl,k]=keys[j]==v
    return hits
def history(x):
    tbase=x['eligible'];inv=np.full(c.T,-1,dtype='i4');inv[tbase]=np.arange(c.S)
    root=Path(os.environ['XVIII'])/'inputs/fixed' if c.REMOTE else c.OLDIN/'direction'
    path=c.pin(root/'direction18.npz',EVENTS)
    # Registration and collision screen precede the historical outcome join.
    t=c.read(path,'assay_lig','assay_t','assay_doc','assay_e','assay_source','eligible')
    c.eq(tbase,np.flatnonzero(t['eligible']))
    lig=t['assay_lig'].astype('i4');tar=inv[t['assay_t']]
    assert lig.min()>=0 and lig.max()<cv.CP
    permit=np.sort(x['address'][x['address']<cv.CP].astype('i4'))
    fp=prints()
    veto=clashes(x['fp'],fp,permit)
    accepted=permit[~veto.any(1)]
    permitted=(tar>=0)&np.isin(lig,permit)
    screened=(tar>=0)&np.isin(lig,accepted)
    c.log('CHEMISTRY REGISTRATION',len(permit),len(accepted),veto.sum(0),permitted.sum(),screened.sum())
    # The retained source pair must have an unambiguous signed role in the
    # original model inputs and the exact ordered document-independent address.
    original=np.repeat(x['address'].astype('i8'),np.diff(x['ptr']))
    u=x['roles']
    sign=((u&5)!=0).astype('i1')-((u&10)!=0)
    usable=(sign!=0)&(original<cv.CP)
    keys=original[usable]*c.S+x['target'][usable]
    order=np.argsort(keys)
    s=sign[usable][order];keys=keys[order]
    assert np.min(np.diff(keys))>0
    rec=np.flatnonzero(screened)
    ids=lig[rec].astype('i8')*c.S+tar[rec]
    ptr=np.searchsorted(keys,ids).clip(0,len(keys)-1)
    found=keys[ptr]==ids
    rec=rec[found];ptr=ptr[found]
    assert len(rec)>10000 and screened[rec].all()
    # Neither raw C/P benchmark labels nor held development outcomes are read.
    with np.load(path,allow_pickle=False)as f:
        y=f['assay_y'][rec].astype('i1')*2-1
        px=f['assay_px'][rec].astype('f')
        year=f['assay_year'][rec].astype('f')
    assert np.isin(y,[-1,1]).all()
    pair=lig[rec].astype('i8')*c.S+tar[rec]
    code,back=np.unique(pair,return_inverse=True);back=back.ravel()
    n=np.bincount(back);mass=np.bincount(back,weights=y)
    ok=(np.abs(mass)==n)[back]&(s[ptr]==y)
    kept=rec[ok]
    a=dict(i=lig[kept],t=tar[kept].astype('i2'),doc=t['assay_doc'][kept],ep=t['assay_e'][kept],
         source=t['assay_source'][kept],event=kept.astype('i4'),y=y[ok],px=px[ok])
    yes=np.isfinite(year[ok])
    report=dict(registered=len(permit),eligible=len(accepted),veto=veto.sum(0).tolist(),
              veto_union=int(veto.any(1).sum()),addressed=permitted.sum(),clean=screened.sum(),
              historical=len(rec),signed=len(kept),roles=c.sig(keys),mismatch=int((s[ptr]!=y).sum()),
              conflict=int((np.abs(mass)!=n).sum()),undated=int((~yes).sum()),
              rows=c.sig(kept),years=[float(np.min(year[ok][yes])),float(np.max(year[ok][yes]))])
    return a,report

def panels(a):
    # A panel is one document, endpoint class and exact set of target rows.
    # The integer map uses bytes, hence no collisions between unequal strings.
    order=np.lexsort((a['t'],a['i'],a['ep'],a['doc']))
    v={key:val[order]for key,val in a.items()}
    diff=0
    for key in ('i','doc','ep'):diff=diff|(np.diff(v[key])!=0)
    starts=np.r_[0,np.flatnonzero(diff)+1,len(order)]
    assert len(starts)>1
    tie=(np.diff(v['t'])<=0)
    tie[starts[1:-1]-1]=False
    assert not tie.any()
    ii=starts[:-1];m=np.diff(starts)
    docs=v['doc'][ii];ep=v['ep'][ii]
    multi=np.flatnonzero(m>=2)
    groups={};assignment=np.full(len(ii),-1,'i4')
    for i in multi:
        key=(int(docs[i]),int(ep[i]),v['t'][starts[i]:starts[i+1]].tobytes())
        assignment[i]=groups.setdefault(key,len(groups))
    card=np.bincount(assignment[multi])
    size=np.zeros(len(ii),'i4');size[multi]=card[assignment[multi]]
    shuffled=np.flatnonzero(size>=2)
    eligible=np.repeat(size>=2,m)
    ids=assignment[shuffled];counts=np.bincount(ids,minlength=len(card))
    order2=np.argsort(ids,kind='stable')
    pos=shuffled[order2]
    rows=starts[pos];cols=m[pos]
    edges=np.cumsum(np.r_[0,cols])
    raw=np.repeat(rows-edges[:-1],cols)+np.arange(edges[-1])
    assert len(raw)==eligible.sum() and np.all(eligible[raw])
    lab=ids[order2]
    index=dict(group=lab,ptr=edges.astype('i4'),cases=np.r_[0,np.flatnonzero(np.diff(lab)!=0)+1,len(pos)].astype('i4'))
    index.update({k:t[raw]for k,t in v.items()})
    start=np.zeros(len(m),'i4')
    start[multi]=np.add.reduceat((v['y']>0).astype('i4'),ii)[multi]
    pairs=start*(m-start)
    stable=orders(index)
    doc=dict(panels=len(m),multi=len(multi),available=np.sum(m*(m-1)//2),decisive=pairs.sum(),
       exact_panels=len(card),with_replicates=np.unique(lab).size,observations=len(pos),
       ligands=len(np.unique(index['i'])),targets=len(np.unique(index['t'])),sources=len(np.unique(index['doc'])),
       size=np.quantile(cols,[0,.25,.5,.9,.99,1]).tolist(),repeats=np.quantile(counts[counts>0],[0,.5,.9,.99,1]).tolist(),
       signed_units=len(raw),contrasts=np.sum(cols*(cols-1)//2),discord=pairs[pos].sum(),
       finite=np.sum(np.isfinite(index['px'])),**stable)
    return index,doc
def orders(b):
    a=b['cases'];p=b['ptr'];rows=0;variable=0;cross=0;different=0
    for lo,hi in zip(a[:-1],a[1:]):
        assert 2<=hi-lo
        sl=slice(p[lo],p[hi])
        t=b['t'][sl].reshape(hi-lo,-1)
        assert np.all(t==t[:1])
        s=b['y'][sl].reshape(t.shape).astype('i4')
        yes=(s>0).astype('i4')
        side=yes.T@(1-yes)
        swapped=(side>0)&(side.T>0)
        n=np.sum(swapped)//2
        variable+=int(n>0)
        cross+=int(n)
        different+=int(np.sum(np.triu((side>0)|(side.T>0),1)))
        rows+=int(s.shape[1]*(s.shape[1]-1)//2)
    return dict(edge_sets=rows,discordant_edges=different,reversing_edges=cross,reversing_sets=variable)
def register():
    x=inputs()
    a,info=history(x)
    c.log('APPROVED',info)
    z,comp=panels(a)
    c.log('CROSSED',comp)
    stamp=c.store(BASE/'registry.npz',z)
    g=c.save(BASE/'registry.json',dict(inputs=[c.PROFILES,EVENTS,cv.SIGNED[0]],code=c.code(SRC),data=stamp,
              fields={k:c.sig(v)for k,v in z.items()},history=info,panels=comp,labels_opened=False))
    c.log('MATCHED REGISTRY',g,stamp)
if __name__=='__main__':register()
