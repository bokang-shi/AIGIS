"""Stage disjoint molecular competitions and frozen background frequencies."""
import time,sys,json,gc,resource
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import tail_score20 as s
import tail_io20 as io
from tail_score20 import demand,sha,sig,SIZE


def disjoint_groups(x,q,seed):
    """Never split a study or an identity between competing calibration banks."""
    groups=x.group[q]
    raw,neutral=(k[q]for k in x.identity)
    primary=np.ascontiguousarray(x.fp[q,0])
    owner=np.arange(len(q))
    def find(i):
        while i!=owner[i]:
            owner[i]=owner[owner[i]]
            i=owner[i]
        return i
    seen={}
    for j in range(len(q)):
        for key in (('group',int(groups[j])),('connectivity',raw[j]),('connectivity',neutral[j]),
                    ('primary',primary[j].tobytes())):
            peer=seen.setdefault(key,j)
            owner[find(j)]=find(peer)
    labels=np.asarray([find(j)for j in range(len(q))])
    unique,counts=np.unique(labels,return_counts=True)
    rng=np.random.default_rng(seed)
    first=np.zeros(len(q),bool)
    load=[0,0]
    for index in np.lexsort((rng.random(len(unique)),-counts)):
        case=0 if load[0]<load[1]else 1
        first[labels==unique[index]]=case==0
        load[case]+=int(counts[index])
    demand(min(load)>len(q)*.25 and not np.isin(labels[first],labels[~first]).any()
           and not np.isin(groups[first],groups[~first]).any(),'Unsafe calibration split')
    demand(not np.isin(np.r_[raw[first],neutral[first]],np.r_[raw[~first],neutral[~first]]).any(),
           'Shared aliases')
    return first,dict(sizes=load,components=len(unique),studies=int(len(np.unique(groups))),
        blocks=[sig(q[first]),sig(q[~first])],seed=seed)


def build(task):
    k,g,trial=task
    started=time.monotonic()
    stem=f'k{k}g{g}'
    with threadpool_limits(2,user_api='openmp'),threadpool_limits(1,user_api='blas'):
        records,x=io.source()
        bank=io.nested(records,x,k,g)
        seed=io.SEED+101*k+g
        side,partitions=disjoint_groups(x,bank.q,seed)
        n=len(side)
        sigs={}
        blocks=[]
        histogram=np.zeros((2,SIZE,s.NL,s.BINS),dtype='i4')
        for lo in range(0,n,s.BATCH):
            sl=slice(lo,lo+s.BATCH)
            a=s.aligned({name:z[sl]for name,z in bank.head.items()},bank.names,bank.posterior[sl])
            h=s.prepared(a)
            if not blocks:
                single=s.prepared(a[:1])
                for key in ('ids','mass','values','bins'):
                    np.testing.assert_array_equal(vars(single)[key],vars(h)[key][:1])
                demand(h.values.shape[2]==133 and h.basic==59,'Layout changed')
                # The 12 strongest candidates from each lock must be present.
                sigs=dict(inputs=sig(a[:1]),proposals=sig(h.ids[:1]),base=sig(h.values[:1]))
            for j,mask in enumerate([side[sl],~side[sl]]):
                if mask.any():histogram[j]+=s.histogram(h.bins[mask])
            del h.bins
            blocks.append(h)
        selection=s.Box(ids=np.concatenate([z.ids for z in blocks]),
             mass=np.concatenate([z.mass for z in blocks]),values=np.concatenate([z.values for z in blocks]))
        del blocks
        codes=selection.ids
        demand(np.all((codes>=0)&(codes<SIZE)) and np.all(np.diff(np.sort(codes,axis=1))>0),
               'Invalid competition')
        shifted=np.empty((n,s.WIDTH,2,s.NL*5),'f2')
        controls=[]
        for j,mask in enumerate([~side,side]):
            refs=s.References(histogram[j],seed+52+j)
            demand(refs.n==int((~mask).sum()),'Incorrect selector background')
            controls.append(dict(n=refs.n,assignment=sig(refs.assignment),gaps=refs.gaps))
            use=np.flatnonzero(mask)
            for lo in range(0,len(use),192):
                idx=use[lo:lo+192]
                group=s.Box(ids=codes[idx],mass=selection.mass[idx])
                for flag in (0,1):
                    shifted[idx,:,flag]=refs.project(group,shuffle=bool(flag))
        demand(np.isfinite(shifted).all(),'Non-finite rarity')
        out=io.TMP/io.token()/(stem+'.npz')
        with out.open('xb')as f:
            np.savez(f,q=bank.q,ids=codes,features=selection.values,calibration=shifted,
                     histogram=histogram.sum(0,dtype='i4'))
        previous=bank.receipt
        del bank
        gc.collect()
        result=dict(fold=k,receiver=g,stage=previous,clearance=partitions,controls=controls,
             packet=sha(out),first=sigs,row_count=n,source=io.SPLIT,labels=False,
             rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,seconds=time.monotonic()-started)
        if trial:
            # Check the public endpoint's output types on a distinct raw role. Never cache labels.
            z=io.fresh(k)
            sl=slice(0,4)
            raw=s.aligned({name:x[sl] for name,x in z.head.items()},z.names,z.posterior[sl])
            trial_q=s.prepared(raw)
            result['fresh_schema']=dict(columns=trial_q.values.shape[2],raw_size=raw.size)
        digest=io.save(io.HOME/io.token()/(stem+'.json'),result)
        print('Rarity evidence',stem,digest,round(time.monotonic()-started,1),flush=True)
        return stem,digest


def run(trial):
    home=io.directory(io.HOME/io.token())
    io.directory(io.TMP/io.token())
    tasks=[(k,g,trial)for k in range(4)for g in range(4)if k!=g]
    started=time.monotonic()
    if trial:
        results=dict([build(tasks[0])])
    else:
        with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'))as pool:
            results=dict(pool.map(build,tasks))
    card=dict(trial=trial,records=results,measurements=0,nodes=SIZE,candidates=s.WIDTH,
       posterior=io.SPLIT,carrier=io.REGISTRATION,gp=io.PRIOR,early=False,operator=sha(s.__file__),
       worker=sha(__file__),inputs=sha(io.__file__),protocol=sha(io.PLAN),elapsed=time.monotonic()-started)
    print('Rarity preparation',io.save(home/'summary.json',card),flush=True)


if __name__=='__main__':
    demand(sys.argv[1:]in (['probe'],['full']),'Expected probe or full')
    run(sys.argv[1]=='probe')
