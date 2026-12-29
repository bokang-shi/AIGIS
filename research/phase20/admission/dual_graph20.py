"""Transfer receptor-local conditionals without using the receptor's own evidence."""
import os,sys,time
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import wave_fit20 as wave
import dual_scan20 as census
from wave_fit20 import w,c,wb,arc
from dual_scan20 import d
SOURCE='6def84b531268765a8b5b2fee36607baa54be0383a8bb6683c0665bf246cd181'
ARMS=('union','null_union','biology','matched','panel')
ROLES=(11,1,2,3,9,10)
FILES=tuple(dict.fromkeys(wave.SCRIPT+census.FILES+('dual_graph20.py','CONDITIONING.md')))
def chemistry(trial):
    h=c.note(d.ROOT/'receipt.json',trial)
    assert h['original']==c.PROFILES and h['libraries']==census.cv.SIGNED
    assert h['script']==c.code(census.FILES) and not h['pilot'] and not h['labels_opened']
    assert h['columns']==list(d.FIELDS) and h['groups']==list(d.KERNELS)
    arr=np.load(c.pin(d.CACHE/'score.npy',h['score']),mmap_mode='r')
    assert list(arr.shape)==h['shape'] and arr.dtype==np.float16
    return h,arr
def extract(local):
    """Leverage and overlap estimates for the true, reversed and independent residual."""
    assert local.shape[-2:]==(len(d.KERNELS),len(d.FIELDS))
    return np.ascontiguousarray(local[:,:,:,ROLES],dtype='f8').reshape(local.shape[:2]+(-1,))
def given(e,y):
    return NS(d=e.d,row=e.row,drop=e.drop,noise=e.noise,prior=e.prior,direct=y[e.row,e.d])
def terms(bank,x,local):
    """Speaker choice and reliability fixed across molecular neighbourhood controls."""
    data=extract(local)
    e=given(w.select(w.witness(x)),data)
    out=np.empty((*x.shape[:2],len(ARMS),len(d.KERNELS),len(ROLES)),'f2')
    for i,n in enumerate(ARMS):
        val=w.project(bank[w.ARMS.index(n)],e)
        out[:,:,i]=val[:,:,:-4].reshape(*x.shape[:2],len(d.KERNELS),len(ROLES))
    assert np.isfinite(out).all()
    return out
def verify(bank,x,local):
    y=extract(local)
    signal=w.witness(x)
    base=w.select(signal)
    e=given(base,y)
    refits=0;error=0.;removal=0.
    checks=np.stack([base.d[:,0],base.d[:,7],base.d[:,-1],np.argmax(base.drop==w.COUNT,axis=1)],axis=1)
    for key in ARMS:
        k=bank[w.ARMS.index(key)]
        got=w.project(k,e)
        for i,t in enumerate(checks):
            for uid in t:
                priors=np.array([j for j in base.d[i]if j!=uid][:w.COUNT])
                m=signal[i,priors]
                mat=k[np.ix_(priors,priors)]+np.diag(.12+.45/(.12+m[:,0]+.35*m[:,1]))
                predicted=np.linalg.solve(mat,k[priors,uid])@y[i,priors]
                error=max(error,np.max(np.abs(got[i,uid,:-4]-predicted)))
                refits+=1
        for col,value in [(0,0.),(3,1.e6)]:
            idx=(np.arange(len(signal)),checks[:,col])
            other=signal.copy()
            other[idx]=value
            altered=y.copy()
            altered[idx]=42.
            new=w.project(k,given(w.select(other),altered))
            removal=max(removal,np.max(abs(new[idx]-got[idx])))
    assert max(error,removal)<2.e-8
    all_rows=terms(bank,x,local)
    for idx in ([1],[0,2,1,2]):c.eq(all_rows[idx],terms(bank,x[idx],local[idx]))
    return all_rows,dict(error=error,own_change=removal,refits=refits,reference=c.sig(all_rows))
def run(mark):
    history,x=chemistry(mark)
    p,doc=wb.f.profiles()
    orig=c.note(w.HOME/'receipt.json',SOURCE)
    assert orig['matrix']==w.BIOLOGY and orig['script']==c.code(wb.SCRIPT)
    z,a,prior=arc.archive(w.STAMP)
    c.eq(z['q'],p['q']);c.eq(z['eligible'],p['eligible'])
    assert history['queries']==c.sig(z['q'])and history['eligibility']==c.sig(z['eligible'])
    bank,stats=w.kernels(p)
    for key in ARMS:assert stats[key]['hash']==orig['statistics'][key]['hash']
    idx=np.array([0,len(x)//2,len(x)-1])
    reference,checks=verify(bank,a[idx],x[idx])
    c.log('CALLABLE TWO-SIDED',checks)
    start=time.perf_counter()
    packet=d.ROOT/'transferred.json';path=d.CACHE/'transferred.npy'
    if packet.exists()or path.exists():raise FileExistsError(path)
    dim=(c.SIZE,*reference.shape[1:])
    chunk=10
    temp=path.with_name('transfer_'+os.environ['PBS_JOBID']+'.npy')
    out=np.lib.format.open_memmap(temp,dtype='f2',shape=dim,mode='w+')
    def project(i):
        sl=slice(i,i+chunk)
        q=terms(bank,a[sl],x[sl])
        out[sl]=q
        return c.sig(q)
    blocks=list(range(0,c.SIZE,chunk));hashes=[]
    with ThreadPoolExecutor(max_workers=min(24,c.THREADS))as pool:
        for j,h in zip(blocks,pool.map(project,blocks)):
            hashes.append(h)
            n=min(j+chunk,c.SIZE)
            if n==c.SIZE or n%(c.THREADS*chunk*6)==0:
                c.log('TWO-SIDED',n,'ETA total',round((time.perf_counter()-start)*c.SIZE/n,1))
    out.flush();del out
    temp.replace(path)
    z=np.load(path,mmap_mode='r');c.eq(z[idx],reference)
    assert all(c.sig(z[j:j+chunk])==h for j,h in zip(blocks,hashes))
    h=c.sha(path)
    token=c.save(packet,dict(chemistry=mark,base=SOURCE,assay=w.STAMP,source=c.code(FILES),
        response_columns=ROLES,arms=ARMS,shape=z.shape,cache=h,verification=checks,labels_opened=False))
    c.log('TRANSFER COMMITTED',token,h)
if __name__=='__main__':
    with c.threadpool_limits(1):run(sys.argv[1])
