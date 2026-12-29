"""Evaluate retained annual forecasts on the complete first-study mixed bank."""
from probe_calendar22 import *
from receptor_evaluation22 import contrast,PINS_EXACT
OLD={
'ind':('rkAskE','08275db4bd9f633ba8b22a30207ff44ae0ff3360f7284b018874476fb5d73e0c'),
'joint':('rkAskF','e4dbb48686a338392c34433427adca3a74324ad64866f804b412be5145288f81')}
def run():
    original={label:open_predictions(*keys)[1]for label,keys in OLD.items()}
    estimates={};provenance={}
    for key,(name,h)in PINS_EXACT.items():
        root,_=folder(name)
        manifest=root/'forecast.json';assert sha(manifest)==h
        note=json.loads(manifest.read_bytes())
        assert note['inputs']['parameters']['policy']==key
        parent=root/'2023'
        p=parent/'measure.json';assert sha(p)==note['studies']['2023_measure']
        row=json.loads(p.read_bytes())
        cfg=parent/'study.json';assert sha(cfg)==row['design']
        config=json.loads(cfg.read_bytes())
        assert config['cut']==2022 and config['query_signs']==0
        fields=data(parent/'measure.npz',row['output'],row['fields'])
        for k,h0 in row['fields'].items():assert digest(fields[k])==h0
        estimates[key]=fields
        provenance[key]=dict(seal=h,header=sha(p),setup=sha(cfg),output=row['output'])
    d=registered();b=unpack_annual(END,readout('rkGraphA',d),d)
    q,t=contacts(d,b,'measure');f=b.info
    for z in estimates.values():EQ(z['rows'],q);EQ(z['target'],t)
    y=d.y[f.observed];assert len(y)==42358
    n=np.bincount(q);positive=np.bincount(q,weights=(y>0))
    assert (positive>0).sum()==25379
    known=d.available[f.index]
    group=d.group[f.index].astype('i8');group[~known]=-1-np.flatnonzero(~known)
    first=d.document[f.observed][np.r_[0,np.flatnonzero(np.diff(q))+1]]
    prior=np.unique(d.group[f.donors][d.available[f.donors]])
    novel=known&~np.isin(group,prior)
    categories=dict(scaffold=group,document=first,library=b.library)
    conditions=dict(earlier_framework=known&~novel,new_framework=novel,many=positive>1,
        common=n>=5,unique=n==2)
    evaluations=contrast(estimates,original,y,categories,conditions)
    assert evaluations['all']['queries']==2664 and evaluations['all']['pairs']==4777
    # Co-offered pairs and all pairs of a query that has at least
    # one co-offered pair have different denominators. Check both.
    signed={}
    for label,expected in [('ind',.899291),('joint',.886890)]:
        check=compare(original[label],y,categories,conditions)
        restricted=check['results']['offered/all']['estimates']['signed']['duel']['second']
        cohort=check['results']['all/had_offer']['estimates']['signed']['duel']['second']
        assert abs(restricted-expected)<1.e-6
        assert abs(evaluations[label+'_both']['scores'][label+'_opposed']['mean']-cohort)<1.e-12
        signed[label]=dict(restricted=restricted,cohort=cohort,offered=check['coverage']['offered'])
        log('cohort',label,restricted,cohort)
    script={k:sha(Path(__file__).with_name(k))for k in ('receptor_calendar22.py','receptor_evaluation22.py',
             'probe_calendar22.py','contest_metrics_late22.py')}
    stamp=dict(code=script,calendar=d.pin,cohort=f.control,comparison=signed,old=OLD,new=provenance,matched=evaluations,
        job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    root,_=folder(os.environ['UNIT']);root.mkdir(exist_ok=True,parents=True)
    out=root/'analysis.json.gz'
    atomic(out,lambda s:s.write(gzip.compress(json.dumps(stamp,default=native,sort_keys=True,
          allow_nan=False).encode(),mtime=0)))
    for k in ['all','ind_both','ind_neither','new_framework']:
        log(k,evaluations[k]['queries'],*[round(evaluations[k]['scores'][j]['mean'],6)for j in (
            'ind_old','ind_opposed','ind_prior','full_coverage','ind_fallback','ind_safe','joint_ensemble')])
    log('done',sha(out),out.stat().st_size)
if __name__=='__main__':run()
