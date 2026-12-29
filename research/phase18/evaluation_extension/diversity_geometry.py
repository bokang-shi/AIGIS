"""Independent, label-free candidate search for a predefined diversity diagnostic."""
from graphs import *
from chemical_ballot import SALTS, split_keys
def belt(r):
    names=['wide']+['digest_'+str(x) for x in SALTS]
    bins={key:split_keys(r.fp[r.rep],seed)[r.group] for key,seed in zip(names[1:],SALTS)}
    dest={k:np.full((N,120 if k=='wide' else 12),-1,'<i2') for k in names}
    reps=r.rep
    t=torch.from_numpy(np.unpackbits(r.fp[reps].transpose(1,0,2).copy(),axis=2))
    area=t.sum(2,dtype=torch.float32).T
    host=r.stable['peer']
    for left in range(0,N,128):
        rr=np.arange(left,min(left+128,N));rad,score=pairwise(r.fp[rr],t,area)
        score[np.arange(len(rr)),r.group[rr]]=-1.
        for h,q in enumerate(rr):
            w=score[h];j=np.flatnonzero(w>=.20749)
            j=j[np.argsort(-w[j],kind='stable')]
            if len(j)<12:top=np.argsort(-w,kind='stable')[:12]
            else:top=j[:12]
            assert np.array_equal(reps[top],host[q])
            if not len(j):continue
            v=reps[j];ok=rad[h,j]>.33
            dest['wide'][q,:min(len(j),120)]=np.where(ok[:120],v[:120],-1)
            for name,g in bins.items():
                positions=np.flatnonzero(g[v]==g[q])[:12]
                dest[name][q,:len(positions)]=np.where(ok[positions],v[positions],-1)
        if left%4096==0:notice('search',left)
        del rad,score
    for key,p in dest.items():
        ok=p>=0
        assert (np.diff(np.sort(p,1),axis=1)[np.sort(p,1)[:,1:]>=0]>0).all()
        assert ((r.group[p]!=r.group[:,None])|~ok).all()
    return dest,{k:dict(distinct=np.bincount(v[r.rep]),rows=np.bincount(v)) for k,v in bins.items()}
def main():
    r=data()
    d,sizes=belt(r)
    f=T/'diversity/geometry.npz';f.parent.mkdir(exist_ok=True)
    if f.exists():
        for k,v in arrays(f).items():assert np.array_equal(v,d[k])
    else:np.savez_compressed(f,**d)
    write(f.with_suffix('.json'),dict(sha=sha(f),parent=sha(T/'graphs.json'),plan=sha(HERE/'DIVERSITY_PLAN.md'),
         code=sha(Path(__file__)),sizes=sizes,actual={k:dig(v) for k,v in d.items()},salts=SALTS))
    notice('geometry done',f.stat().st_size)
if __name__=='__main__':main()
