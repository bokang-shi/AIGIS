"""Portable lookup of historical signals. Row keys are never used as features."""
import numpy as np
import wave20 as w
import admit20 as c

ARMS=('biology','matched','panel')
DIRECT=(0,1,4,7)
def inputs(curve,wave):
    """Addresses may be gathered in any order; score fields have all been locked."""
    assert curve.shape[-2:]==(12,11) and wave.shape[-2:]==(len(w.ARMS),10)
    assert wave.shape[:-2]==curve.shape[:-2]
    sig=curve[...,0:4,:][...,DIRECT]
    val=wave[...,[w.ARMS.index(k)for k in ARMS],:]
    return np.concatenate([sig.reshape(*sig.shape[:-2],16),val.reshape(*val.shape[:-2],30)],axis=-1,dtype='f2')
def collect(stamp):
    import wave_fit20 as f
    z,x,t=f.archive(stamp)
    profile,_=f.wb.f.profiles()
    d,_,q=c.roster(c.archive())
    c.eq(q,z['q']);c.eq(d['eligible'],z['eligible'])
    where=np.zeros((len(q),c.S+1),bool)
    i=np.arange(len(q))[:,None]
    for k in range(4):where[i,d[f'slate{k}'][q]]=True
    r,s=np.nonzero(where[:,:-1])
    keys=(r*c.S+s).astype('i4')
    assert len(keys)==1534590 and np.min(np.diff(keys))>0
    a=np.empty((len(keys),46),'f2')
    for off in range(0,len(keys),16384):
        sl=slice(off,off+16384)
        a[sl]=inputs(x[r[sl],s[sl]],t[r[sl],s[sl]])
    assert np.isfinite(a).all()
    assay=profile['assay'][5].astype('f2')
    packet=dict(keys=keys,signals=a,placement=profile['placement'],eligible=d['eligible'],
                fold=z['fold'],q=q,assay=assay)
    out=c.STORE/'expert_A'
    digest=c.store(out/'support.npz',packet)
    h=c.save(out/'support.json',dict(fields={k:c.sig(v)for k,v in packet.items()},scores=digest,
        source=c.code(f.SCRIPT+('wave_inputs20.py',)),wave=stamp,labels_opened=False,contracts=c.PROFILES))
    c.log('SUPPORT PACKET',h,digest,(out/'support.npz').stat().st_size)
if __name__=='__main__':
    import sys
    collect(sys.argv[1])
