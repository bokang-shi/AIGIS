"""Bounded-memory rebuild of the corrected discrete graph and supplied-library partitions.

Below .20749 a neighbour cannot pass radius > .33 or outrank one that does.
We store only the participating edges, retaining their exact positions after taking
twelve from the complete supplied library. Omitted slots have zero message weight.
"""
from simulate import *
from collections import defaultdict
def layout(r):
    layouts={};info={}
    for seed in SEEDS:
        rand=np.random.default_rng(seed).permutation(len(r.rep))
        for size in SIZES:
            name=f'random_{size}_{seed}'
            g=rand[r.group]//size
            n=np.bincount(g);u=np.bincount(g[r.rep])
            layouts[name]=g
            info[name]=dict(libraries=len(n),component_limit=size,seed=seed,smallest=int(n.min()),largest=int(n.max()),
                            median_seen=int(np.median(n[g])),last_distinct=int(u[-1]),final_count=int(n[-1]))
    return layouts,info
def pairwise(x,bank,area):
    q=torch.as_tensor(np.unpackbits(x,axis=2),dtype=torch.float32)
    a=q.sum(2)
    for i,w in enumerate(W):
        cross=q[:,i]@bank[i].float().T
        sim=cross/(a[:,i,None]+area[:,i][None]-cross).clamp_min(1)
        if i==0:radius=sim;blend=w*sim
        else:blend.add_(sim,alpha=w)
        del sim,cross
    score=.42*radius+.58*blend
    return radius.numpy(),score.numpy()
def build(r):
    reps=r.rep.astype('i4')
    layouts,sizes=layout(r)
    assert np.array_equal(r.study[r.rep][r.group],r.study)
    # Connected paper components have one representative per identity group.
    assert np.array_equal(r.paper[r.rep][r.group],r.paper)
    names=['full','paper','other_paper','other_component','no_scaffold','eligible_first',*layouts]
    banks={k:np.full((N,12),-1,'i2') for k in names}
    t=torch.from_numpy(np.unpackbits(r.fp[reps].transpose(1,0,2).copy(),axis=2))
    area=t.sum(2,dtype=torch.float32).T
    count=np.zeros(N,'i4')
    # Cohorts have intact alias components. The scaffold intervention excludes
    # the rep's matching scaffold; natural alias alternatives are tested separately.
    host=r.stable['peer']
    rankloss=0;maxlen=0
    for left in range(0,N,128):
        rr=np.arange(left,min(left+128,N));rad,score=pairwise(r.fp[rr],t,area)
        score[np.arange(len(rr)),r.group[rr]]=-1.
        for h,q in enumerate(rr):
            w=score[h];j=np.flatnonzero(w>=.20749)
            j=j[np.argsort(-w[j],kind='stable')]
            if len(j)<12:top=np.argsort(-w,kind='stable')[:12]
            else:top=j[:12]
            banks['full'][q]=reps[top]
            maxlen=max(len(j),maxlen)
            if not len(j):continue
            candidate=reps[j];valid=rad[h,j]>.33;count[q]=valid.sum()
            a=candidate[valid][:12]
            banks['eligible_first'][q,:len(a)]=a
            rankloss+=len(a)-valid[:12].sum()
            def record(name,same):
                use=np.flatnonzero(same)[:12];v=use[valid[use]]
                if len(v):banks[name][q,np.flatnonzero(valid[use])]=candidate[v]
            same=r.paper[candidate]==r.paper[q]
            record('paper',same);record('other_paper',~same)
            record('other_component',r.component[candidate]!=r.component[q])
            # The alias-group requirement holds for the larger component.
            record('no_scaffold',r.scaffold[candidate]!=r.scaffold[q])
            for key,g in layouts.items():record(key,g[candidate]==g[q])
        if left%2048==0:
            notice('rebuild',left,'max viable',maxlen,'CPU vs GPU',int((banks['full'][:left+len(rr)]!=host[:left+len(rr)]).sum()))
        del rad,score
    del t,area
    stats=dict(positions=int((banks['full']!=host).sum()),rows=int((banks['full']!=host).any(1).sum()),
               displaced=int(rankloss),density=float(count.mean()),max_degree=int(count.max()),unique=len(reps))
    for name,p in banks.items():
        ok=p>=0
        assert ((r.group[p]!=r.group[:,None])|~ok).all()
        assert ((np.diff(np.sort(p,1),1)!=0)|(np.sort(p,1)[:,1:]<0)).all()
    return banks,sizes,stats
def main():
    r=data()
    assert note(T/'ties.json')['replay']==sha(T/'replay.json')
    # Confirm token recipe and canonical representative order under the released API.
    assert np.array_equal(r.token,portable.tokens(r.slate.astype('<i2'),r.ids.astype('<i2')))
    banks,sizes,stats=build(r)
    notice('geometry',stats)
    f=T/'graphs.npz'
    if f.exists():
        for k,p in arrays(f).items():assert np.array_equal(p,banks[k])
    else:np.savez_compressed(f,**banks)
    write(T/'graphs.json',dict(source=sha(Path(__file__)),input=sha(T/'ties.json'),sha=sha(f),
        diameter=stats,partitions=sizes,hashes={k:dig(a) for k,a in banks.items()}))
    notice('committed',sha(T/'graphs.json'),f.stat().st_size)
if __name__=='__main__':main()
