"""Collect geometry blocks and verify population boundaries and typed pair counts."""
import sys,json,time,os
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
from io22 import note,sha,log,load,save,HOME,THREADS
SOLVER='787ee8c3c19cae92ed46bdf9f6daa2de8f82de16600368aa31ca17589e7dc6fb'
ROOT=HOME/'results/geometry'
SCR=Path(os.environ['SCR'])/'geometry'
AXES={'historical':(0,658360),'choice':(658360,659689),'later':(659689,678013),
      'earlier':(678013,681545),'kinase_history':(681545,745414),'kinase_panel':(745414,746361)}
TOTAL=746361
FIELDS={'topology':(0,336),'shape0':(336,672),'moment0':(672,732),
        'shape1':(732,1068),'moment1':(1068,1128),'permuted':(1128,1464)}
def check_one(x,valid,cols,expected):
    # Interpolation splits the unit mass for each unordered pair linearly.
    # Quantisation of square roots to half precision perturbs squared mass.
    r=np.square(x[valid,cols[0]:cols[1]].astype('f').reshape(-1,28,12)).sum(2)
    assert np.allclose(r,expected[valid],rtol=.00245,atol=.015)
def collect(tag):
    book=ROOT/tag
    place=SCR/tag
    place.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    cards={};batches={};settings=None
    for j in range(6):
        card=book/f'shard{j}.json'
        val=json.loads(card.read_bytes())
        c=val['cfg']
        if settings is None:settings=c
        assert c==settings and c['code']==SOLVER and c['style']=='dual'and c['blocksize']==4096 and c['groups']==6
        assert val['shard']==j
        cards[j]=sha(card)
        for key,digest in val['parts'].items():
            k=int(key);assert k not in batches and k%6==j
            batches[k]=digest
    assert set(batches)==set(range((TOTAL+4095)//4096))
    def check(k):
        path=book/f'part{k}.json'
        assert sha(path)==batches[k]
        q=json.loads(path.read_bytes())
        assert q['block']==k and q['cfg']==settings
        x=load(path.with_suffix('.npz'),q['digest'])
        ids,z,r=x['ids'],x['values'],x['reason']
        np.testing.assert_array_equal(ids,np.arange(4096*k,min(4096*(k+1),TOTAL)))
        assert z.shape==(len(ids),1464) and z.dtype==np.float16 and np.isfinite(z).all()
        assert (r<8).all() and np.bincount(r,minlength=8).tolist()==q['coverage']
        valid=(r==0)|(r==7)
        assert not np.any(z[~valid,336:]) and not np.any(z[r==7,732:1128])
        mass=np.square(z[:,:336].astype('f').reshape(-1,28,12)).sum(2)
        for key in ['shape0','shape1','permuted']:
            take=valid if key!='shape1'else r==0
            check_one(z,take,FIELDS[key],mass)
        return ids,z,r,x['atoms'],q['seconds']
    path=place/'bank.npy'
    arr=np.lib.format.open_memmap(path.with_suffix('.partial'),mode='w+',dtype='f2',shape=(TOTAL,1464))
    reasons=np.full(TOTAL,255,'u1');atoms=np.zeros(TOTAL,'i4');elapsed=0.
    with ThreadPoolExecutor(max_workers=min(THREADS,12))as pool:
        for i,(ids,x,r,n,delta)in enumerate(pool.map(check,sorted(batches))):
            arr[ids]=x;reasons[ids]=r;atoms[ids]=n;elapsed+=delta
            if i%20==0:log('BLOCK',i,round(time.monotonic()-t,1))
    arr.flush();del arr
    assert np.max(reasons)<=7
    path.with_suffix('.partial').replace(path)
    axis=save(book/'axis.npz',reason=reasons,atoms=atoms)
    coverage={}
    for label,(l,r)in AXES.items():
        y=reasons[l:r]
        coverage[label]=dict(n=r-l,both=int((y==0).sum()),one=int((y==7).sum()),miss=int(((y!=0)&(y!=7)).sum()),
                             groups=np.bincount(y,minlength=8).tolist())
    receipt=dict(solver=SOLVER,collector=sha(Path(__file__)),parts=batches,shards=cards,source=settings,
                 axes=AXES,fields=FIELDS,digest=sha(path),axis=axis,coverage=coverage,
                 sum_block_seconds=round(elapsed,1),job=os.environ['PBS_JOBID'],time=round(time.monotonic()-t,1))
    log('FINISH',note(book/'verified.json',receipt),receipt['digest'],coverage)
if __name__=='__main__':collect(sys.argv[1])
