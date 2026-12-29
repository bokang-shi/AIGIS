"""Build one independent molecule-conditioned graph bank without reading any outcome."""
import os,sys,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
import admit20 as c
import wave20 as w
import arc20 as a
import field20 as f
SCRIPT=a.NAMES+f.NAMES+('wave20.py','wave_build20.py','WAVE.md')
def build(pilot):
    fixture=w.fixture()
    p,h=f.profiles()
    z,x,_=a.archive(w.STAMP)
    for name in ('q','eligible','fold'):c.eq(z[name],p[name])
    bank,stats=w.kernels(p)
    c.log('MATRICES',[(k,round(r.get('minimum',0.),6),r.get('moved',''))for k,r in stats.items()])
    e=x[[0,len(x)//2,len(x)-1]]
    y=w.witness(e)
    checks={name:w.verify(k,y)for name,k in zip(w.ARMS,bank)}
    v=w.evaluate(bank,e)
    c.eq(v[:1],w.evaluate(bank,e[:1]))
    c.eq(v[[2,0,2]],w.evaluate(bank,e[[2,0,2]]))
    c.log('LEAVE-ONE-RECEPTOR',max(d['err']for d in checks.values()),max(d['own_signal_change']for d in checks.values()))
    threads=min(24,c.THREADS)
    ids=np.arange(len(x))
    if pilot:ids=np.linspace(0,len(x)-1,num=224,dtype=int)
    dim=(len(ids),c.S,len(w.ARMS),len(w.FIELDS))
    root=w.HOME if not pilot else c.STORE/'wave_probe'
    packet=root/'receipt.json'
    if packet.exists():raise FileExistsError(packet)
    if pilot:out=np.zeros(dim,'f2')
    else:
        pth=w.CACHE/'predictions.npy';pth.parent.mkdir(exist_ok=True,parents=True)
        if pth.exists():raise FileExistsError(pth)
        working=pth.with_name('gp_'+os.environ['PBS_JOBID']+'.npy')
        out=np.lib.format.open_memmap(working,mode='w+',dtype='f2',shape=dim)
    start=time.perf_counter()
    chunk=13
    def calculate(i):
        sl=slice(i,min(i+chunk,len(ids)))
        y=w.evaluate(bank,x[ids[sl]])
        out[sl]=y
        return c.sig(y)
    slices=list(range(0,len(ids),chunk))
    stamps=[]
    with ThreadPoolExecutor(max_workers=threads)as pool:
        for startid,stamp in zip(slices,pool.map(calculate,slices)):
            stamps.append(stamp)
            n=min(startid+chunk,len(ids))
            if n%(chunk*threads*5)==0 or n==len(ids):
                c.log('PROJECTION',n,'projected',round((time.perf_counter()-start)/n*len(x),2))
    if not pilot:
        out.flush();del out
        working.replace(pth)
        out=np.load(pth,mmap_mode='r')
        c.eq(out[[0,len(out)//2,len(out)-1]],v)
        digest=c.sha(pth)
    else:
        c.eq(out[[0,-1]],v[[0,-1]])
        digest=c.sig(out)
    assert all(c.sig(out[i:i+chunk])==d for i,d in zip(slices,stamps))
    sl=np.linspace(0,len(out)-1,num=48,dtype=int)
    compact=out[sl].astype('f')
    limits=[compact.min(axis=(0,1,2)).tolist(),compact.max(axis=(0,1,2)).tolist()]
    receipt=dict(script=c.code(SCRIPT),pilot=pilot,history=f.HISTORY,matrix=w.BIOLOGY,source=w.STAMP,
        keys=list(w.ARMS),fields=list(w.FIELDS),cache=digest,shape=dim,statistics=stats,no_labels=True,
        fixture=fixture,checks=checks,limits=limits,roster=c.sig(z['q']),support=c.sig(z['support']))
    stamp=c.save(packet,receipt)
    c.log('CONDITIONAL EVIDENCE',stamp,digest,limits)
if __name__=='__main__':
    assert sys.argv[1]in ('pilot','full')
    with c.threadpool_limits(1):build(sys.argv[1]=='pilot')
