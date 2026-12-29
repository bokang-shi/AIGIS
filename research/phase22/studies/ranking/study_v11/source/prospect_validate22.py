"""Reopen sealed, omitted-year forests to test their 2023 predictions.

One paired difference per historical debut molecule, with alternative
clustering by chemical scaffold, first report and entire molecular library.
Year 2023 is diagnostic development data. Final supplied outcomes and
experimental addresses are never read by this script.
"""
from prospect_duel22 import *
from scipy.special import stdtrit
CHECKS={'rkDuelC':'e778a27b94c0735e78563034b666c05edf42fe28132ae659344280af72f35aff',
        'rkDuelD':'29aee6771ece9efd79275a245b82df27dc62ae38cf809400b699bef7bf2641be'}
def branches(name,d):
    h,s=folder(name)
    p=h/'forecast.json'
    assert sha(p)==CHECKS[name]
    m=json.loads(p.read_bytes())
    doc=h/'inputs.json';assert sha(doc)==m['script']
    cfg=json.loads(doc.read_bytes());c=NS(**cfg['policy'])
    assert cfg['calendar']==d.pin and cfg['input']==AGG and c.stop==END-1
    assert m['source']==cfg['program']==sha(Path(__file__).with_name('prospect_duel22.py'))
    z=packet(s,END,cfg)
    out={}
    for name,k in m['models'].items():
        tag=h/(name+'.json');assert sha(tag)==k
        rec=json.loads(tag.read_bytes())
        assert rec['origin']==sha(doc)and rec['model']==sha(tag.with_suffix('.pkl'))
        predictor,receipt=fit(s,name,h,cfg,c)
        assert receipt==k
        value=predict(predictor,z,name)
        assert digest(value)==m['outputs'][str(END)][name]
        out[name]=value
        del predictor
    return NS(m=m,values=mix(out,z['ids']),ids=z['ids'],labels=z['labels'],inputs=cfg['cohorts'][str(END)])
def scoring(b,t):
    result={}
    for name,raw in b.values.items():
        ix=np.argsort(-raw,axis=1,kind='stable')[:,:10]
        v=b.labels[np.arange(len(ix))[:,None],ix]
        a=(v>0);w=(v<0)
        ap=(a*a.cumsum(1)/np.arange(1,11)).sum(1)/t.clip(min=1)
        metrics=dict(map10=ap,hit1=a[:,0].astype('f'),hit10=a.any(1).astype('f'),recall10=a.sum(1)/t.clip(min=1),
                a1=a[:,0].astype('f'),w1=w[:,0].astype('f'),a10=a.sum(1),w10=w.sum(1))
        old=b.m['validated'][name]
        assert abs(ap[t>0].mean()-old['map10'])<1.e-11
        for key in ('a1','w1','a10','w10'):assert np.sum(metrics[key])==old[key]
        result[name]=metrics
    return result
def paired(x,g):
    labels,k,n=np.unique(g,return_counts=True,return_inverse=True)
    m=len(labels)
    if m<2:return dict(groups=m)
    v=np.bincount(k.ravel(),weights=x,minlength=m)
    delta=x.mean()
    width=stdtrit(m-1,.975)*np.sqrt(m/(m-1))*np.linalg.norm(v-n*delta)/len(x)
    j=v.argmax()
    return dict(groups=m,delta=delta,lo=delta-width,hi=delta+width,macro=(v/n).mean(),
           up=int((v>1.e-10).sum()),down=int((v< -1.e-10).sum()),remove=float((v.sum()-v[j])/(len(x)-n[j])))
def assess(d,y,scores):
    f=y.info
    first=f.index
    ligand=d.i[f.observed]
    query=np.searchsorted(first,ligand)
    active=d.y[f.observed]>0
    n=np.bincount(query,minlength=len(first));t=np.bincount(query,weights=active,minlength=len(first))
    material=d.available[first]
    scaffold=d.group[first].astype('i8');scaffold[~material]=-1-np.flatnonzero(~material)
    paper=d.document[f.observed][np.r_[0,np.flatnonzero(np.diff(query))+1]]
    # Use the document associated with the lowest-index assay target
    # for this ligand if several papers report it during the first year.
    links=dict(scaffold=scaffold,document=paper,library=y.library)
    historical=np.unique(d.group[f.donors][d.available[f.donors]])
    unseen=material&~np.isin(scaffold,historical)
    subgroups=dict(all=n>0,single=t==1,mixed=(t>0)&(t<n),multiple=t>1,
           new_framework=unseen,old_framework=material&~unseen)
    x,z=[scoring(b,t)for b in scores]
    report={}
    for model,measures in x.items():
        detail={}
        for group,mask in subgroups.items():
            stats={}
            for key,a in measures.items():
                b=z[model][key]
                use=mask&((t>0)if key in ('hit1','hit10','map10','recall10')else True)
                change=(b-a)[use];levels=links if key=='map10'else dict(scaffold=scaffold)
                stats[key]=dict(n=int(use.sum()),first=float(a[use].mean()),second=float(b[use].mean()),
                     delta=float(change.mean()),net=float(change.sum()),up=float(np.maximum(change,0.).sum()),
                     lost=float(np.maximum(-change,0.).sum()),clusters={k:paired(change,g[use])for k,g in levels.items()})
            detail[group]=stats
        report[model]=detail
        for group in ('all','new_framework'):
            u=detail[group]['map10'];print(model,group,u['n'],round(u['first'],6),round(u['second'],6),round(u['delta'],6))
    out=dict(n=len(t),positive=int((t>0).sum()),groups={k:len(np.unique(v))for k,v in links.items()},
           framework=int(material.sum()),new_framework=int(unseen.sum()),
           records=len(ligand),year=END,calendar=d.pin,annual=f.control,matched=report,
           inputs=CHECKS,source=sha(Path(__file__)),design=AGG,
           job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    return out
def native(o):
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o))
def main():
    torch.set_num_threads(1)
    d=registered()
    y=unpack_annual(END,readout('rkGraphA',d),d)
    with threadpool_limits(limits=int(os.environ['THREADS']),user_api='openmp'):
        raw=[branches(k,d)for k in CHECKS]
    for study in raw:
        np.testing.assert_array_equal(answers(y,d,study.ids),study.labels)
    v=assess(d,y,raw)
    root,_=folder(os.environ['UNIT']);root.mkdir(parents=True,exist_ok=True)
    path=root/'paired.json'
    record(path,json.loads(json.dumps(v,default=native,allow_nan=False)))
    log('saved',sha(path),path.stat().st_size)
if __name__=='__main__':main()
