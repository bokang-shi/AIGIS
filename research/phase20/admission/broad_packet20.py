"""Compact historical-only inputs for a wide neural challenge."""
import sys,time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
import numpy as np
import admit20 as c
STAMP='6def84b531268765a8b5b2fee36607baa54be0383a8bb6683c0665bf246cd181'
ROOT=c.STORE/'broad_A'
# Scales are fixed, training- and input-independent. c.PROFILES includes the
# approved roster; only fingerprints and historical signals are used here.
def encode(a,scale=1.):
    return np.clip(np.rint(a.astype('f')*scale),-127,127).astype('i1')
def signals(raw,cur,gp,r,t,union=(6,7)):
    assert raw.shape[1:]==(c.S,3,2)and raw.dtype==np.float32
    m=raw[:,:,:,0]
    centered=m-m.mean(1,keepdims=True,dtype='f8').astype('f')
    direct=cur[r,t].astype('f')
    items=[encode(centered[r,t],9.),encode(raw[r,t,:,1],15.)]
    items.append(encode(direct[:,[0,2,3],4]-.35,229.))
    items.append(encode(7.-direct[:,[0,2,3],1],16.))
    items.append(encode(np.log1p(direct[:,[0,2],7]),26.))
    for j in union:
        p=gp[r,t,j].astype('f')
        combined=np.stack((p[:,0],p[:,2]-p[:,3],p[:,6]),axis=-1)
        items.append(encode(np.arcsinh(combined),66.))
    out=np.ascontiguousarray(np.concatenate(items,axis=1),dtype='i1')
    assert out.shape==(len(r),20)
    return out
def build():
    import wave_fit20 as g
    import field20 as fx
    import molecule20 as mol
    files=tuple(dict.fromkeys(g.SCRIPT+('broad_packet20.py','WIDE_CHALLENGE.md')))
    z,x,gp=g.archive(STAMP);p,h=fx.profiles();raw=fx.raw(p,h)
    c.eq(p['q'],z['q']);c.eq(p['eligible'],z['eligible'])
    d,_,q=c.roster(c.archive());c.eq(q,z['q']);c.eq(z['eligible'],d['eligible'])
    assert g.w.ARMS[6:] == ('union','null_union')
    index=fx.address(d,p)
    hit=np.zeros((c.SIZE,c.S),bool)
    rows,targets=np.divmod(index,c.S);hit[rows,targets]=True
    c.eq(np.flatnonzero(hit.ravel()),index)
    out=np.empty((len(index),20),dtype='i1')
    positions=np.r_[0,np.cumsum(hit.sum(1))]
    def process(j):
        k=min(j+52,c.SIZE);sl=slice(j,k)
        w=slice(positions[j],positions[k]);a=rows[w]-j;t=targets[w]
        logits=np.stack([u[sl]for u in raw],axis=2)
        top=mol.supports(p,logits)
        c.eq(p['top'][sl],top)
        packet=signals(logits,x[sl],gp[sl],a,t)
        if j==0:
            v=signals(logits[:1],x[:1],gp[:1],a[a==0],t[a==0]);c.eq(v,packet[a==0])
        out[w]=packet
        return c.sig(packet)
    with ThreadPoolExecutor(max_workers=min(20,c.THREADS))as pool:
        checks=list(pool.map(process,range(0,c.SIZE,52)))
    c.log('WIDE SIZE',len(index),len(checks),out.min(0).tolist(),out.max(0).tolist())
    # Store contiguous upper portions separately so a failed copy is recoverable.
    def block(j):
        i,jj=np.linspace(0,len(index),5,dtype=int)[j:j+2]
        path=ROOT/(f'packet{j}.npz')
        key=c.store(path,dict(x=out[i:jj]))
        return dict(key=key,n=jj-i,bytes=path.stat().st_size,name=path.name)
    with ThreadPoolExecutor(max_workers=4)as pool:
        chunks=list(pool.map(block,range(4)))
    mask=c.store(ROOT/'mask.npz',dict(bits=np.packbits(hit,axis=1),q=q,eligible=p['eligible'],top=p['top']))
    tag=c.save(ROOT/'packet.json',dict(files=c.code(files),stamp=STAMP,current=fx.HISTORY,
        held_labels=False,labels_opened=False,query=c.sig(q),entries=c.sig(index.astype('i4')),top=c.sig(p['top']),
        positions=mask,chunks=chunks,values=c.sig(out),targets=c.sig(p['eligible']),labels=0))
    c.log('WIDE REGISTERED',tag,mask,sum(r['bytes']for r in chunks)+(ROOT/'mask.npz').stat().st_size)
if __name__=='__main__':
    with c.threadpool_limits(limits=1):build()
