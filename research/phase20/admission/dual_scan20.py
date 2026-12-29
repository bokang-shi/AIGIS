"""Acquire, verify and seal the ligand-kernel scores. Uses no benchmark labels."""
from pathlib import Path
import sys,os,time
import numpy as np
import dual20 as d
from dual20 import c,cv
FILES=d.FILES+('dual_scan20.py',)
def archive(probe):
    assert c.REMOTE
    root=c.STORE/'dual_probe'if probe else d.ROOT
    cache=c.CACHE/'dual_probe'if probe else d.CACHE
    meta=root/'receipt.json';cache.mkdir(exist_ok=True,parents=True)
    if meta.exists()or (cache/'score.npy').exists():raise FileExistsError('already completed')
    model,p,stats=d.bind()
    checked=d.check(model,p['fp'])
    c.log('DUAL INVERSE',checked)
    # Query axis is the established eligible subset with no overlap warnings.
    assert np.all(np.diff(p['q'])>0)and np.all(np.diff(p['eligible'])>0)and len(p['q'])==c.SIZE
    take=np.arange(c.SIZE)[::87]if probe else np.arange(c.SIZE)
    target=(len(take),c.S,len(d.KERNELS),len(d.FIELDS))
    temp=cache/('score_'+os.environ['PBS_JOBID']+'.npy')
    values=np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=target)
    step=c.THREADS*4;start=time.perf_counter();hashes=[]
    for j in range(0,len(take),step):
        sl=slice(j,j+step)
        y=model.project(p['fp'][take[sl]],c.THREADS)
        assert np.min(y[...,11])>=-1.e-5 and np.max(y[...,11])<=1.000001
        half=y.astype('f2')
        values[sl]=half
        hashes.append(c.sig(half))
        n=min(j+step,len(take))
        if probe or j%(step*12)==0 or n==len(take):
            c.log('MOLECULES',n,round((time.perf_counter()-start)*c.SIZE/n,1))
    values.flush();del values
    where=cache/'score.npy'
    temp.replace(where)
    z=np.load(where,mmap_mode='r')
    for j,t in zip(range(0,len(take),step),hashes):assert c.sig(z[j:j+step])==t
    h=c.sha(where)
    mark=c.save(meta,dict(script=c.code(FILES),original=c.PROFILES,libraries=cv.SIGNED,pilot=probe,
              checked=checked,history=stats,queries=c.sig(p['q'][take]),eligibility=c.sig(p['eligible']),
              labels_opened=False,location=where,shape=target,score=h,tools=model.toolchain,
              columns=d.FIELDS,groups=d.KERNELS))
    c.log('DUAL PROJECTION',mark,h)
if __name__=='__main__':
    assert sys.argv[1]in ('pilot','all')
    with c.threadpool_limits(1):archive(sys.argv[1]=='pilot')
