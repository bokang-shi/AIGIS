"""Evaluation-only receiver for the final historical tetrad networks."""
from extended_strata22 import *
from molecular_attribution22 import direct
def readall(name,d):
    base=ARCHIVE/('tetrad_'+name)
    meta=file(base/'forecast.json')
    assert meta['query_keys']==sig(d.keys)
    check(TESTS/'unsigned.npz',meta['compact'])
    check(HERE/'tetrad_apply22.py',meta['script'])
    p=check(base/'sealed.json',meta['checkpoint'])
    doc=file(p);spec=doc['protocol'];train=spec['fit']
    assert train['name']==name and len(doc['history'])==train['epochs']
    assert doc['model']==meta['network']and doc['policy']=='final EMA'
    for script,h in spec['scripts'].items():check(HERE/script,h)
    inputs=spec['inputs']
    assert inputs['controls']==INDEP and inputs['molecules']==440759
    assert inputs['assays']==690642 and inputs['paired_ligands']
    check(OUT/'retrospective/inspection/expanded_audit.json',inputs['guard'])
    check(OUT/'broad_screen/union.json',inputs['filter'])
    raw=read(check(base/'final.npz',meta['outputs']))
    for k,v in raw.items():assert meta['forecasts'][k]==sig(v)
    eq(raw['q'],d.q);eq(raw['axis'],d.axis)
    assert np.isfinite(raw['probes']).all()and np.isfinite(raw['values']).all()
    assert raw['values'].shape==(len(d.keys),4)
    assert raw['probes'].shape==(len(d.q),50,4)
    orders=dict(zip(meta['heads'],np.moveaxis(raw['orders'],1,0)))
    for z in orders.values():checkorder(z,d.axis)
    trace=dict(fit=sha(p),model=meta['network'],scores=meta['outputs'],receipt=sha(base/'forecast.json'),
            release=doc['release'],job=doc['job'],conditions=spec)
    return NS(orders=orders,values=raw['values'].astype('f8'),probes=raw['probes'],trace=trace)
def compare(names,tag):
    d=questions()
    others,trace=scored(['common','chemical'],d)
    h=Audit()
    p,m,known,present=comparisons(h,d,others)
    forecasts={};records={};v={};modes={}
    for name in names:
        x=readall(name,d)
        records[name]=x.trace
        forecasts[name]=x.orders
        r,a,s,px=x.values.T
        v[name]=s;v[name+'_dose']=px;v[name+'_active']=a;v[name+'_combined']=s+.35*px
        modes[name]={k:h.summary(h.flags(v,d.q),d.q)for k,v in x.orders.items()}
    base=next(iter(v))
    v.update(others)
    if 'matched'in v:
        for key in ('common','chemical','pair_strict','off','repeat','hard'):
            if key in v:v['joint_'+key]=.5*(v[key]+v['matched'])
        if 'repeat'in v and 'hard'in v:
            v['three']=(v['matched']+v['repeat']+v['hard'])/3.
            v['three_legacy']=.55*v['three']+.25*v['common']+.20*v['pair_strict']
    diff={k:y[p.left]-y[p.right]for k,y in v.items()}
    diff['cp_prior']=ledger().cp.logits[p.active]-ledger().cp.logits[p.negative]
    reverse,m['reversible']=reversible(h,diff,p)
    m['one_way']=~m['reversible']
    m['out_groups']=~np.isin(h.groups[p.query],[10,20,21])
    main=paired_within(h,p,m,v)
    global_auc=discrimination(h,d,v,known,present)
    ranks=direct(h,d.q,forecasts)
    for label in ('all','novel','reversible','outside','out_groups'):
        a=main[label]
        print(label,a['n'],*[k+'='+str(round(a['results'][k]['mean'],5))for k in names])
    for k in names:
        print(k,round(modes[k]['mixed']['map10'],5),
          *[round(global_auc['all']['results'][k][s],5)for s in ('population','target_mean')],
          *[round(reverse[f]['scores'][k]['pair_mean'],5)for f in ('1','3','10')])
    dst=OUT/'retrospective/tetrad'/(tag+'.json')
    report(dst,dict(script=sha(Path(__file__)),ref=base,selection=d.doc,bank=BANK,
         input=records,archive=trace,rank=ranks,slates=modes,opportunities=main,roc=global_auc,
         reversal=reverse))
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('tag');arg.add_argument('arms',nargs='+')
    a=arg.parse_args();compare(a.arms,a.tag)
