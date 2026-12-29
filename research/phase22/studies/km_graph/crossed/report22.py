"""Verify six repeated double exclusions and score only immutable forecasts."""
from pathlib import Path
import json,sys,os,time
from collections import defaultdict
from threadpoolctl import threadpool_limits
import numpy as np
import base20 as b

ROOT=Path(os.environ['XXII'])
ARCHIVE={
 'bindingdb':('conditioned_a','d4cca375d117fa494bbcd6bc0f06aedcdf6fa0ff2ccb55e2622b87be5e7c444a','in_classifier',
              ('condition','no_t5','in_fp','in_total','initial'),.712380),
 'biosnap':('dual_graph_a','dc9a12fc56625cd778151d7687c914c5cb83ae28df2999e94559d7ea4ab8f868','add_paired_avg',
            ('add_relation_avg','reference','midpoint','add_mix'),.846976)}

def prior(tag):
    folder,pin,primary,controls,value=ARCHIVE[tag]
    root=b.RUN/folder/'report'/tag
    assert b.sha(root/'verified.json')==pin
    receipt=b.get(root/'verified.json')
    p=root/'forecasts.npz';assert b.sha(p)==receipt['files'][p.name]
    v=b.array(p)
    names=v['names'].tolist()
    assert primary in names and len(names)==len(set(names))
    return v,names,primary,controls,value

def density(m,i,j,sd,cell,z):
    path=m/f'{sd}_{cell:02d}'
    card=b.get(path.with_suffix('.json'))
    assert card['cfg']['cell']==cell and card['cfg']['seed']==sd and not card['held_outcomes']
    assert card['cfg']['training']==b.digest(i) and card['cfg']['held']==b.digest(j)
    assert card['cfg']['label']==b.digest(z['y'][i])
    f=path.with_suffix('.npz')
    assert card['data']==b.sha(f)
    a=b.array(f);np.testing.assert_array_equal(a.pop('i'),i);np.testing.assert_array_equal(a.pop('j'),j)
    # The individual roles preserve unequal attention to tabular context.
    # Contrast the unrestricted and reassigned interaction models.
    for method in ['molecule','aligned','reassigned']:
        a[method]=.32*a[method+'_linear']+.43*a[method+'_shallow']+.25*a[method+'_local']
    a['marginal']=a['margins_shallow']
    a['paired_shallow']=a['aligned_shallow']-a['margins_shallow']
    a['interaction']=a.pop('paired_shallow')
    a['projection']=a['aligned']-a['reassigned']
    a['protein_increment']=a['aligned']-a['molecule']
    a['fused']=.55*a['aligned']+.15*a['marginal']+.30*a['joint_only_shallow']
    return a,dict(stamp=b.sha(path.with_suffix('.json')),settings=card['cfg']['code'],time=card['seconds'])

def variance(m,i,j,sd,cell,z):
    result={};seen={}
    for label in ['aligned','reassigned','chemistry']:
        path=m/f'{sd}_{cell}_{label}.npz'
        p=path.with_suffix('.json')
        card=b.get(p)
        c=card['cfg']
        assert c['arm']==label and c['cell']==cell and c['seed']==sd
        assert c['training']==b.digest(i) and c['forecast']==b.digest(j) and card['digest']==b.sha(path)
        d=b.array(path)
        np.testing.assert_array_equal(d['i'],i);np.testing.assert_array_equal(d['j'],j)
        for key in ['fixed_total','learned_molecule','learned_target','learned_cross','learned_total']:
            if key in d:result[label+'_'+key]=d[key].astype('d')*float(d['scale'])
        result[label]=result.pop(label+'_learned_total')
        it=int(d['selected']);trace=d['trace']
        assert 0<=it<=c['steps'] and trace[it,1]<=trace[0,1]+1.e-7
        np.testing.assert_allclose(d['learned_coef'],trace[it,2:],rtol=1.e-5)
        seen[label]=dict(stamp=b.sha(p),time=card['time'],iteration=it,source=c['source'],weights=dict(
            zip(d['keys'].tolist(),d['learned_coef'].astype('d').tolist())))
    result['projection']=result['aligned']-result['reassigned']
    result['interaction']=result['aligned_learned_cross']
    result['protein_increment']=result['aligned']-result['chemistry']
    return result,seen

def run(tag,series,kind,output):
    start=time.monotonic()
    directory=ROOT/'results'/'crossed'/output/tag
    directory.mkdir(parents=True,exist_ok=True)
    root=ROOT/'models'/'crossed'/series/tag
    v,names,primary,others,baseline=prior(tag)
    signature={};data={}
    if kind=='density':reader=density
    elif kind=='variance':reader=variance
    else:raise ValueError(kind)
    labels=['aligned','projection','interaction','protein_increment']
    labels+=['fused','molecule','marginal','joint_only_shallow']if kind=='density'else['aligned_fixed_total','chemistry','aligned_learned_target','aligned_learned_molecule']
    for sd in b.SEEDS:
        z=b.pack(tag,sd)
        np.testing.assert_array_equal(z['fold'],v['fold'+str(sd)])
        base={name:v[str(sd)][:,names.index(name)]for name in (primary,*others)if name in names}
        old=base[primary];y=z['y']
        merged={}
        for cell in range(16):
            i,j=b.cut(z['fold'],cell);b.disjoint(z,i,j)
            raw,pins=reader(root,i,j,sd,cell,z)
            signature[f'{sd}_{cell}']=pins
            for name,x in raw.items():
                key=merged.setdefault(name,np.full(len(y),np.nan))
                assert np.isnan(key[j]).all()
                key[j]=x
        assert all(np.isfinite(r).all()for r in merged.values())
        # Fixed-strength global sensitivities; no held-cell centering, fitted
        # test-location or adaptive coefficient. Offsets cancel in cell ranks.
        ref=.12 if kind=='density'else .45
        extra={}
        for name in labels:
            for weight in [ref*.40,ref,ref*2.25]:
                extra['add_'+name+'_'+format(weight,'.4g')]=old+merged[name]*weight
        if kind=='density':
            for label in ['aligned','reassigned','molecule']:
                extra['add_'+label+'_weak']=old+.05*merged[label]
        data[sd]=(z,{**base,**merged,**extra})
    rec=directory/'issued.json'
    b.write(rec,dict(tag=tag,version=series,previous=ARCHIVE[tag][1],cells=signature,
        writer=b.sha(Path(__file__)),job=os.environ['PBS_JOBID'],source=os.environ['REL'],unit=kind))
    predictors=list(data[b.SEEDS[0]][1])
    with threadpool_limits(1,user_api='blas'):
        files=b.evaluate(tag,data,directory,'phase22_'+kind,[primary,'aligned','reassigned'],predictors)
    import csv
    with (directory/'summary.tsv').open()as f:rows=list(csv.DictReader(f,delimiter='\t'))
    x=next(y for y in rows if y['method']==primary)
    assert abs(float(x['auroc'])-baseline)<.000001
    for metric in ('auroc','ap','within_drug','within_protein'):
        r=max(rows,key=lambda x:float(x[metric]));b.log(tag,metric,r['method'],r[metric],x[metric])
    b.write(directory/'verified.json',dict(files=files,prior=ARCHIVE[tag][1],tag=tag,source=series,
             test_count=len(data[b.SEEDS[0]][0]['y']),primary='aligned',prior_method=primary,
             issued=b.sha(rec),methods=len(predictors),seconds=time.monotonic()-start))
    b.log('RESULT',b.sha(directory/'verified.json'))
if __name__=='__main__':run(*sys.argv[1:])
