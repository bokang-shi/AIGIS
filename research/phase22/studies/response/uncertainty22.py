"""Paired response effects with delete-one chemical and paper sensitivity.

For within-receptor rankings the same compound may contribute to hundreds
of receptors. Delete every comparison that involves a group, then re-form
eligible receptors and recalculate the average. Separately retain the
historical target-grouped interval on the original population.
"""
import sys,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from profile_grade22 import verify,index,old,ev,ROOT,json
import offset22,remix22,migrate22
from paired_dose22 import write,data
from blend_dose22 import stamp

CHOICES=[
 ('query_mixed','query_exchange_guarded_sim_threshold','choice'),
 ('query_mixed','query_exchange_guarded_sim_threshold','query_exchange_guarded_scrambled_sim_threshold'),
 ('query_mixed','query_exchange_guarded_sim_threshold','original_distribution'),
 ('query_Kd','exchange_turn_guard_bias_biology','moleculeV'),
 ('protein_mixed','effect_native','effect_scrambled'),
 ('protein_mixed','effect_native','effect_permuted'),
 ('protein_mixed','offset_kernel_raw_strong','paired'),
 ('protein_mixed','kernel_anchor','kernel_scrambled0'),
 ('protein_mixed','kernel_anchor','mean_scrambled'),
 ('protein_mixed','remote_intercept_sequence_broad','kernel_anchor'),
 ('protein_mixed','remote_intercept_sequence_broad','paired'),
 ('protein_mixed','remote_intercept_sequence_broad','remote_intercept_decoy_broad'),
 ('protein_mixed','remote_intercept_sequence_broad','remote_intercept_biology_broad'),
 ('protein_mixed','remote_intercept_sequence_broad','lift_sequence'),
 ('protein_Kd','remote_intercept_sequence_broad','paired'),
 ('protein_different_scaffold','remote_intercept_sequence_broad','paired'),
 ('protein_same_paper_Kd','remote_intercept_sequence_broad','paired'),
]
def paired(a,t,x,mid,each,names,ix,jx):
    records=[]
    pairs=np.repeat(np.arange(len(each)),each)
    assert pairs.shape==ix.shape
    for axis,key in [('molecule',a['i']),('scaffold',a['group'][a['i']]),
                     ('paper',a['doc']),('target',a['j'])]:
        i=key[ix];j=key[jx]
        levels=np.unique(np.r_[i,j])
        if axis=='paper':levels=levels[levels>0]
        if len(levels)<3:continue
        estimates=[]
        for level in levels:
            cut=(i!=level)&(j!=level)
            if not cut.any():continue
            # Index all original groups, including ones that disappear.
            n=np.bincount(pairs[cut],minlength=len(each))
            m=n>0
            left=np.add.reduceat(x*cut[:,None],np.cumsum(each)-each,axis=0)
            estimates.append((left[m]/n[m,None]).mean(0))
        if len(estimates)<3:continue
        tmp=np.stack(estimates)
        width=1.96*np.sqrt((len(tmp)-1)/len(tmp)*np.square(tmp-tmp.mean(0)).sum(0))
        for l,(model,ref)in enumerate(names):
            records.append(dict(task=t,model=model,ref=ref,axis=axis,groups=len(tmp),n=len(each),delta=mid[l],
               leave_min=tmp[:,l].min(),leave_max=tmp[:,l].max(),lo=mid[l]-width[l],hi=mid[l]+width[l]))
    return records

def rows():
    wanted={v for row in CHOICES for v in row[1:]}|{'kernel_scrambled'+str(i)for i in range(5)}
    wanted.add('exchange_turn_guard_adjust_biology')
    cells=index()
    provenance={}
    with np.load(ROOT/'reference.npz')as f:out={k:f[k][cells]for k in f.files}
    assert old.sha(ROOT/'reference.npz')==remix22.PRIOR
    for mod,tag in [(offset22,'offsetA'),(remix22,'remixA'),(migrate22,'migrateA')]:
        meta,proof=verify(mod,tag)
        provenance[tag]=proof
        for k,x in mod.forecasts():
            if k not in wanted:continue
            assert stamp(x)==meta['predictions'][k] and k not in out
            out[k]=x[cells]
    out['mean_scrambled']=np.mean([out['kernel_scrambled'+str(i)]for i in range(5)],axis=0)
    assert not wanted-set(out)
    return out,provenance

def run(dest):
    path=ROOT/dest
    path.mkdir(exist_ok=True,parents=True)
    assert not (path/'verified.json').exists()
    scores,origins=rows()
    a,q,prev,ext=old.load_inputs()
    assert np.array_equal(index()[0],a['i']) and np.array_equal(index()[1],a['j'])
    targets=data()['targets']
    delete=[];effects=[];sections=[]
    for t,g,n,ix,jx in ev.diag.panels(a):
        names=[(m,r)for k,m,r in CHOICES if t==k]
        if not names:continue
        order=hashlib.sha256(np.column_stack([ix,jx]).astype('<i4').tobytes()).hexdigest()[:16]
        assert order==ext['groups'][t][0]
        baseline={k:np.array(tally)/(2.*n)for k,tally in zip(ext['models'],ext['groups'][t][1])}
        def paired_score(v):return .5+.5*np.sign(v[ix]-v[jx])
        votes={m:paired_score(scores[m])for m in {k for p in names for k in p}}
        means={m:np.add.reduceat(v,np.cumsum(n)-n)/n for m,v in votes.items()}
        z=np.column_stack([votes[m]-votes[r]for m,r in names])
        delta=np.asarray([np.mean(means[m]-means[r])for m,r in names])
        delete.extend(paired(a,t,z,delta,n,names,ix,jx))
        if t.startswith('protein'):
            keys=a['j'][ix[np.cumsum(n)-n]]
            keep=np.isin(keys,targets)
            for label,ok in [('profiled',keep),('outside',~keep)]:
                for m in list(dict.fromkeys([r[0]for r in names]))+['paired']:
                    if not ok.any():continue
                    u=means[m][ok]
                    vs=means['paired'][ok]
                    sections.append(dict(task=t,method=m,domain=label,n=int(ok.sum()),pairs=int(n[ok].sum()),
                        score=u.mean(),paired=vs.mean(),delta=(u-vs).mean(),kd=baseline['avg_kd'][ok].mean(),
                        ranks=baseline['equal_rank'][ok].mean()))
        for m,r in names+[(m,r)for m in dict.fromkeys([r[0]for r in names])
                            for r in ('avg_kd','avg_ic50','avg_ki','equal_rank')]:
            x=means[m];ref=(baseline if r in baseline else means)[r]
            d=x-ref
            u=ev.diag.error(d,g)
            _,ixg=np.unique(g,return_inverse=True)
            tally=np.bincount(ixg.ravel(),weights=d)
            effects.append(dict(task=t,method=m,ref=r,n=len(n),groups=len(tally),pairs=int(n.sum()),
               score=x.mean(),baseline=ref.mean(),delta=d.mean(),lo=d.mean()-u,hi=d.mean()+u,
               wins=int((tally>1.e-10).sum()),losses=int((tally< -1.e-10).sum()),axis=order))
        print('PAIRED',t,len(names),flush=True)
    records={k:ev.export(path,k,v)for k,v in [('influence',delete),('contrasts',effects),('anchors',sections)]}
    write(path/'verified.json',dict(tables=records,inputs=origins,archive=old.DIAGNOSTIC,code=old.sha(Path(__file__))))
    print('SIGNED',old.sha(path/'verified.json'),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):run(*sys.argv[1:])
