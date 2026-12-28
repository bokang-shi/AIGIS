"""Use one historical molecule as a signed comparison between two incoming nominations."""
import os,json,ctypes,tempfile,subprocess,time
from pathlib import Path
import numpy as np
from scipy.special import log_expit
import gate20 as gates
from gate20 import prior
ROOT=prior.HOME/'results/biology/contrast_a'
MARGINS=prior.ARCHIVE/'nErrRelay/c2633d04e4ad53a6/346054.pbs-8'
SOURCE='3147a25cf22deaaa9cc63e1b4987ae96dda50584921ce5c6d503773dd06512e4'
LIBRARY=prior.HOME/'results/joint/residual_libraries/9d12fccb59b55339/346113.pbs-8'
PINS=('ff131cfd4f9cd288072ba38b1f62f1dded71082cbdee318b08fac41bac431c36',
      '24b21598138257b5c7a380ee32e8a646a286412cb78f61071c21b6f448d2833a',
      'df13f45e934bf08a48f0d06c1e944fdf84a978f554ab3d33f14cf84d6519a9ee',
      'be5547735e05f3dfb1b7d0ec842838d7387d5167de3d821e35884e2e7da95257')
WIDTH=48
def code():
    return {k:prior.sha(Path(__file__).with_name(k))for k in
        ('attribution20.py','closest20.cpp','gate20.py','contrast20.py','contrast20.cpp','CONTRAST.md')}

def index(axis):
    f=Path(os.environ['XIX'])/'inputs/independent/profiles/late_inputs.npz'
    with np.load(prior.verify(f,prior.HISTORIES['late']))as x:
        np.testing.assert_array_equal(axis,x['eligible'])
        addr=x['address'].astype('i4')
        owners=np.repeat(np.arange(len(addr),dtype='i4'),np.diff(x['ptr']))
        r=x['roles'];t=x['target'].astype('i4')
    ca=(r&5)!=0;cn=(r&10)!=0
    a=(ca&~cn)|((~ca&~cn)&((r&96)==32))
    w=(~ca&cn)|((~ca&~cn)&((r&96)==64))
    assert not (a&w).any() and t.min()>=0 and t.max()<2117 and addr.min()>=0 and addr.max()<1401655
    apos=np.flatnonzero(a & (np.bincount(owners[w],minlength=len(addr))[owners]>0))
    start=np.r_[0,np.bincount(t[apos],minlength=2117).cumsum()].astype('i4')
    by=owners[apos][np.argsort(t[apos],kind='stable')]
    weak=np.r_[0,np.bincount(owners[w],minlength=len(addr)).cumsum()].astype('i4')
    assert start[-1]==len(by)and weak[-1]==w.sum() and np.all(owners[1:]>=owners[:-1])
    return start,by,addr,weak,t[w]

def kernel():
    with tempfile.TemporaryDirectory()as place:
        p=Path(place)/'contrast.so'
        subprocess.run(['g++','-std=c++17','-march=native','-O3','-fPIC','-fopenmp','-shared',
                         str(Path(__file__).with_suffix('.cpp')),'-o',str(p)],check=True)
        f=ctypes.CDLL(str(p)).contrast
        f.restype=None;f.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*11
        return f

def decisions(panel,raw,a,w,pair):
    assert np.all(pair<=a[:,:,None])and np.all(pair<=w[:,None,:])
    assert not np.any(np.diagonal(pair,axis1=1,axis2=2))
    inv=pair.transpose(0,2,1)
    matched=np.clip((pair-.24)/.26,0,1)*np.clip((pair-inv)/.15,0,1)
    evidence=matched.max(2)
    against=matched.max(1)
    risk=np.minimum(np.clip((w-.24)/.26,0,1),np.clip((w-a)/.15,0,1))
    r=np.arange(WIDTH)
    simple=-np.log1p(r)
    weight=np.sqrt(1/(1+.25*r))
    boost=np.max(matched*weight[None,None,:],axis=2)
    lower=np.max(matched*weight[None,:,None],axis=1)
    shift=boost-lower
    def choose(score,hold=3):
        score=score.copy()
        score[:,:hold]=1e4-r[:hold]
        return np.take_along_axis(panel,np.argsort(-score,axis=1,kind='stable')[:,:10],axis=1)
    arms={
        'base':panel[:,:10],'paired':choose(raw-1.6*against),
        'reverse':choose(raw-1.6*evidence),'marginal':choose(raw-1.6*risk),
        'combined':choose(raw-1.6*np.maximum(risk,against)),
        'local':choose(raw+1.6*shift),'free':choose(raw+1.6*shift,0),
        'free_risk':choose(raw-1.6*risk,0),'rank_pair':choose(simple-1.6*against),
        'rank_risk':choose(simple-1.6*risk),'rank_both':choose(simple-1.6*np.maximum(risk,against)),
        'rank_local':choose(simple+1.6*shift)}
    for name,order in arms.items():
        if not name.startswith('free'):np.testing.assert_array_equal(order[:,:3],panel[:,:3])
        assert np.all(np.diff(np.sort(order,1),axis=1)>0)
    return arms

def main():
    tic=time.monotonic();dest=ROOT/os.environ['PBS_JOBID']
    doc=json.loads(prior.verify(MARGINS/'summary.json',SOURCE).read_bytes())
    assert doc['measurements']==0 and not doc['peer']
    with np.load(prior.verify(MARGINS/'scores.npz',doc['packet']))as f:
        q=f['q'];roles=f['fold'];axis=f['eligible'];scores=f['assigned']
        ids=f['candidates'][:,doc['mapping']['assigned']]
    assert scores.shape==ids.shape==(18323,112)and np.isfinite(scores).all()
    order=np.argsort(-scores,axis=1,kind='stable')
    ids=np.take_along_axis(ids,order,axis=1)
    scores=log_expit(np.take_along_axis(scores,order,axis=1))
    scan=prior.kernel();contrast=kernel()
    bank=gates.historical();refs=gates.references('late',axis);support=index(axis)
    records={};dest.mkdir(exist_ok=False,parents=True)
    for k in range(4):
        idx,fp,t,prob,provenance=gates.read('late',k);del prob
        np.testing.assert_array_equal(axis,t)
        ix=np.searchsorted(q,idx);np.testing.assert_array_equal(q[ix],idx)
        assert np.all(roles[ix]==k)
        with np.load(prior.verify(LIBRARY/f'late_{k}_whole.npz',PINS[k]))as h:
            np.testing.assert_array_equal(h['q'],idx)
            np.testing.assert_array_equal(h['eligible'],axis)
            np.testing.assert_array_equal(h['assigned'],ids[ix,:10])
            joint=h['assigned_relay']
        ix2=np.argsort((ids[ix,:,None]==joint[:,None,:]).any(2),axis=1,kind='stable')[:,:WIDTH-10]
        more=np.take_along_axis(ids[ix],ix2,axis=1)
        whole=np.column_stack((joint,more))
        for name,targets,v in [('independent',ids[ix,:WIDTH],scores[ix,:WIDTH]),
                               ('joint',whole,-np.log1p(np.arange(WIDTH))[None].repeat(len(ix),0))]:
            keys=np.searchsorted(axis,targets).astype('i4')
            np.testing.assert_array_equal(axis[keys],targets)
            assert np.all(np.diff(np.sort(keys,1),axis=1)>0)
            def compute(ss):
                block=np.ascontiguousarray(keys[ss]);query=np.ascontiguousarray(fp[ss])
                n=len(query);mask=np.zeros((n,len(axis)),bool);pos=np.arange(n)[:,None]
                mask[pos,block]=True
                a,w=[x[pos,block]for x in gates.compare(query,mask,bank,refs,scan)]
                pairs=np.zeros((n,WIDTH,WIDTH),'f')
                data=(query,bank[0],prior.COUNTS[query].sum(1,dtype='i4'),bank[1],block,*support,pairs)
                assert len(data)==11 and all(z.flags.c_contiguous for z in data)
                assert query.dtype==bank[0].dtype==np.uint8 and all(y.dtype==np.int32 for y in data[2:-1])
                contrast(n,WIDTH,len(axis),*[int(x.ctypes.data)for x in data])
                return decisions(targets[ss],v[ss],a,w,pairs),int(np.count_nonzero(pairs))
            answers,hits=compute(slice(None))
            for small in (np.arange(12)[::-1],np.array([12])):
                z,_=compute(small)
                for arm,a in answers.items():np.testing.assert_array_equal(a[small],z[arm])
            label=name+str(k);p=dest/(label+'.npz')
            with p.open('xb')as g:np.savez_compressed(g,ids=idx,axis=axis,**answers)
            records[label]=dict(output=prior.sha(p),inputs=provenance,historical_preferences=hits,n=len(idx))
            print(label,len(idx),hits,round(time.monotonic()-tic,3),flush=True)
    manifest=dest/'sealed.json'
    manifest.write_text(json.dumps(dict(archives=[SOURCE,*PINS],sources=code(),records=records,arms=list(answers),
                                       labels=False,refit=False),sort_keys=True))
    print('SEALED',prior.sha(manifest),flush=True)
if __name__=='__main__':main()
