"""Six approved study comparisons, positive-count AP and paired cluster intervals."""
import json,sys,time,os
from pathlib import Path
import numpy as np
from scipy.special import expit
import approved22 as u
import measure20 as m
from io22 import save,note,sha,log,provenance,load

FIRST='568888476ab87c1e0679641cb6a1bb3e6f2b18707fd8634ba57eaf4759f0a8e3'
def references():
    base=u.KIN/'workstation/packets/ksq_a/workstation/kinase/square_a/review'
    if not base.is_dir():base=u.INPUT/'square_a/review'
    controls=u.controls()
    controls.update(load(base/'base.npz',FIRST,['first']))
    return controls

def std(x):
    return u.standard(x,eps=.0001,cap=10.)
def aggregate(v):
    return np.mean([std(x)for x in v],axis=0)

def collect(key,arms):
    parent=u.OUTPUT/key
    models=u.MODEL/key
    signature={}
    tests={}
    for mode in arms:
        z={}
        for fold in u.b.FOLDS:
            dest=parent/mode
            p=dest/(fold+'.json')
            signature[mode+'/'+fold]=sha(p)
            meta=json.loads(p.read_text())
            assert meta['fold']==fold and meta['mode']==mode and not meta['mask_before_issue']
            assert meta['base']==u.SCREEN and meta['nested']==u.NESTED
            assert all(sha(models/mode/fold/f)==dg for f,dg in meta['models'].items())
            d=load(p.with_suffix('.npz'),meta['packet'])
            idx=d.pop('idx')
            with np.load(u.b.FILES/'surface.npz',allow_pickle=False)as old:
                np.testing.assert_array_equal(idx,old['held_'+fold])
            for k,v in d.items():
                if k not in z:z[k]=np.full((947,424),np.nan,'f')
                assert np.isnan(z[k][idx]).all()
                z[k][idx]=v
        assert all(np.isfinite(x).all() for x in z.values())
        if 'anchor'in tests:np.testing.assert_array_equal(z['anchor'],tests['anchor'])
        else:tests['anchor']=z['anchor']
        for name,sub in [('full',['ap','quantile','broad','sparse']),('cut',['ap','sparse']),
                         ('dose',['quantile']),('global',['broad'])]:
            seq={k:v for k,v in z.items() if any(k.startswith(p) for p in sub)}
            tests[mode+'_'+name]=aggregate(seq.values())
            for epoch in (60,155,270):
                tests[mode+'_'+name+str(epoch)]=aggregate([v for k,v in seq.items()if k.endswith(str(epoch))])
        for k,v in z.items():
            if k!='anchor':tests[mode+'_'+k]=v
    return tests,signature

def evaluate(dest,methods,ref,signature,contrasts=()):
    dest.mkdir(parents=True,exist_ok=True)
    assert not (set(methods)&set(ref))
    assert all(x.shape==(947,424) and np.isfinite(x).all() for x in list(methods.values())+list(ref.values()))
    # Stored individual issue packets are immutable. An aggregate file holds
    # the analysis-ready combinations, excluding outside methods.
    names=[k for k in methods if k.endswith(('full','cut','global','dose')) or k.startswith('pool_')]
    combined=save(dest/'combinations.npz',**{k:methods[k] for k in names})
    proof=note(dest/'issued.json',dict(**provenance(__file__),per_case=signature,forecast_keys=list(methods),
               controls=list(ref),combined=combined,controls_digest=[u.ORIGIN,u.RECEPTOR,FIRST],labels=False))
    d=u.observed()
    rows=[];vectors={}
    all_scores={**ref,**methods}
    for key,v in all_scores.items():
        _,vectors[key]=u.b.series(rows,d.y,v,d.published,d.study,key)
    pkis=[v for v in rows if v['study']=='pkis1']
    equal=[v for v in rows if v['study']=='equal_study']
    check={v['method']:v for v in pkis}
    for key,metric,gold in [('ppb3_mean','map10',.5998045964705235),('receptor','map10',.3911447826017797),
           ('first','auroc',.8766667218431046),('ppb4_max','map10',.41356002523759416)]:
        assert abs(check[key][metric]-gold)<1.e-10,(key,check[key])
        assert check[key]['n']==184 and check[key]['with_hits']==123
    selected=[]
    for part in (pkis,equal):
        for metric in ('map10','auroc','hit1','recall','objective'):
            top=max((v for v in part if v['method'] in methods),key=lambda x:x[metric])
            selected.append(top['method'])
            log(top['study'],metric,top['method'],top[metric],top['map10'],top['auroc'])
    pre=[name for name in ['merged_full','merged_dose','merged_cut','pool_half','pool_quarter']if name in methods]
    order=list(dict.fromkeys(pre+selected))
    pairs=list(contrasts)+[(a,b)for a in order for b in ['ppb3_mean','ppb4_max','receptor','first','learned_dynamic']]
    vectors['mix']=vectors['receptor']
    effects=m.intervals(d,vectors,pairs)
    # Selected subgroup curves are descriptive. Use the receptor total as a
    # denominator for panel summaries and leave zero-active queries visible.
    strata=[]
    for cohort,scope in [('pkis1',d.study=='pkis1'),('all_six',np.ones(len(d.y),bool))]:
        v=vectors['receptor']
        for kind,mask in [('one',v[:,1]==1),('two_four',(v[:,1]>=2)&(v[:,1]<=4)),('multiple',v[:,1]>=5),
                          ('top_sparse',(v[:,0]>=100)&(v[:,1]>=1)&(v[:,1]<=3))]:
            group=scope&mask
            if not group.any():continue
            for a in list(ref)+order:
                strata.append(dict(cohort=cohort,stratum=kind,method=a,groups=len(np.unique(d.group[group])),
                                   **u.b.summary(vectors[a][group])))
    tables={}
    for name,v in [('scores',rows),('paired',effects),('strata',strata)]:
        path=dest/(name+'.tsv');u.b.table(path,v);tables[name]=sha(path)
    record=dict(issued=proof,tables=tables,predefined=pre,selected=selected,studies=list(u.b.STUDIES),
             evaluation='common 364 measured kinases, positive query AP at ten, strict inhibition >65 percent',
             exploratory=True,group_bootstrap=4096,uses_reserved_outcomes=False)
    log('KINASE_AUDIT',note(dest/'summary.json',record))
    return order,all_scores

def main(key,analysis,*arms):
    dest=u.OUTPUT/analysis
    a,receipt=collect(key,arms)
    ref=references()
    prior=ref['receptor']
    a['pool_half']=aggregate([prior,a['merged_full']])
    a['pool_quarter']=.75*std(prior)+.25*std(a['merged_full'])
    for label in ('full','dose','cut','global'):
        for weight in (.15,.35,.60):
            a['pool_'+label+str(weight)]=(1.-weight)*std(prior)+weight*std(a['merged_'+label])
    comparisons=[('merged_'+focus,mode+'_'+focus)for mode in arms if mode!='merged' for focus in ['full','dose','cut']]
    return evaluate(dest,a,ref,receipt,comparisons)
if __name__=='__main__':main(*sys.argv[1:])
