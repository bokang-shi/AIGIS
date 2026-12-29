"""Read twelve already-issued temporal libraries and retain paired comparisons."""
from pathlib import Path
import os,sys,time,json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import graph22 as g
import roster22 as m
import eval22 as r
from graph22 import sha,OUT,SCR,N,THREADS,write,prepare
ISSUE='128b34a5a55bf3783803a3751ca59870f8f0c64b3f4d116f1c8d3c28695885c1'
SUBSET='a99e5e16fc4baf56a9641114316bff2973798e34aab34d5fd6c1bb0f5a230425'
def registry(tag,seeds):
    proof={};sim=[]
    def check(seed):
        p=OUT/tag/str(seed)/'issued.json'
        q=json.loads(p.read_bytes())
        assert q['exact_probes']==72 and q['seed']==seed and q['code']==ISSUE and q['engine']==r.ENGINE and q['subset']==SUBSET
        assert q['bases']==m.BASE and q['methods']==m.METHOD and q['layouts']==m.L
        assert q['menus']==g.UPLOAD and not q['labels'] and q['graph']==g.GRAPH
        for name,dg in q['files'].items():assert sha(SCR/tag/str(seed)/name)==dg
        return sha(p),q
    with ThreadPoolExecutor(max_workers=4)as pool:
        for seed,(d,q)in zip(seeds,pool.map(check,seeds)):
            proof[seed]=d
            for name,s in zip(m.L,q['avg_similarity']):
                j={'mixed128':0,'mixed1024':1}.get(name)
                sim.append(dict(seed=seed,layout=name,nearest=s,closer=q['changed_nearest'][j]if j is not None else 'NA'))
    return proof,sim

def main(tag,label,seeds):
    start=time.monotonic()
    assert len(seeds)==len(set(seeds))==12
    proof,sim=registry(tag,seeds)
    dest=OUT/label;dest.mkdir(exist_ok=True,parents=True)
    z=prepare()
    b=r.evaluation()
    originals={k:r.measure(z['orders'][:,z['names'].tolist().index(k)],b)for k in m.BASE}
    index={}
    tables={}
    individual=[];stability=[]
    summary={}
    n=len(seeds)
    for name in m.BASE:
        base=originals[name]
        index[name,'single','single']=base.ap[b.pos]
        totals=[[[]for _ in m.METHOD]for j in m.L]
        def trial(task):
            pred,j,k=task
            a=r.measure(np.ascontiguousarray(pred[:,j,k]),b)
            return a.totals,a.ap[b.pos]
        with ThreadPoolExecutor(max_workers=min(18,THREADS))as pool:
            for seed in seeds:
                pred=np.load(SCR/tag/str(seed)/(name+'.npy'),mmap_mode='r')
                assert pred.shape==(N,len(m.L),len(m.METHOD),10)
                ids=[(pred,j,k)for j in range(len(m.L))for k in range(len(m.METHOD))]
                for (_,j,k),(s,v)in zip(ids,pool.map(trial,ids)):
                    key=name,m.L[j],m.METHOD[k]
                    if key not in index:index[key]=np.zeros(len(v))
                    index[key]+=v/n
                    totals[j][k].append(s)
                    individual.append(dict(base=name,layout=m.L[j],method=m.METHOD[k],seed=seed,**s))
        for j,l in enumerate(m.L):
            for k,rule in enumerate(m.METHOD):
                raw=totals[j][k]
                scores=np.array([a['map10']for a in raw])
                x={q:np.mean([a[q]for a in raw])for q in raw[0]}
                assert abs(x['map10']-index[name,l,rule].mean())<1.e-10
                sub=r.paired(index[name,l,rule]-base.ap[b.pos],b.sc)
                row=dict(base=name,layout=l,method=rule,**x,**sub,spread=scores.std(ddof=1),worst=scores.min(),
                      best=scores.max(),gains=int((scores>base.totals['map10']).sum()),
                      net_active=x['active10']-base.totals['active10'],net_weak=x['weak']-base.totals['weak'])
                stability.append(row)
                summary[name,l,rule]=row
        print('DONE',name,round(time.monotonic()-start,2),flush=True)
    pairs=[]
    def compare(a,c):
        x=index[a];y=index[c]
        assert len(x)==len(y)==80526
        pairs.append(dict(left='/'.join(a),right='/'.join(c),map_left=x.mean(),map_right=y.mean(),**r.paired(x-y,b.sc)))
    for name in m.BASE:
        for l in m.L:
            for fixed in m.METHOD[:-1]:
                compare((name,l,'consensus'),(name,l,fixed))
        for rule in m.METHOD:
            for a,c in [('related16','random16'),('related128','random128'),('related1024','random1024'),
                        ('mixed128','related16'),('mixed1024','related16'),('related16','random1024'),
                        ('mixed1024','random1024'),('related1024','related16')]:
                compare((name,a,rule),(name,c,rule))
    for n1 in ['XIX_recovery','hybrid_certain_selective','balanced']:
        for n2 in ['ppb3_mean','ppb3_max','ppb4_max']:
            for l in m.L:
                for rule in m.METHOD:compare((n1,l,rule),(n2,l,rule))
    for name,rows in [('partitions',sim),('estimates',stability),('contrasts',pairs),('replicates',individual)]:
        tables[name]=r.table(dest/(name+'.tsv'),rows)
    rec=dict(reader=sha(Path(__file__)),evaluation=r.EVAL,source=ISSUE,operator=r.ENGINE,subset=SUBSET,
        forecasts=proof,job=os.environ['PBS_JOBID'],release=os.environ['REL'],tables=tables,
        elapsed=round(time.monotonic()-start,2),repetitions=n,positive=int(b.pos.sum()),counts=len(individual),
        cohorts=N,bases={k:v.totals for k,v in originals.items()})
    write(dest/'verified.json',rec)
    print('VERIFIED',label,sha(dest/'verified.json'))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],list(map(int,sys.argv[3].split(','))))
