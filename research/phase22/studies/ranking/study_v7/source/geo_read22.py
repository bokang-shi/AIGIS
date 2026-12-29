"""Read matched molecular geometry regressors on the common two-conformer subset."""
from molecular_attribution22 import *
import argparse
def replay(name):
    root=ARCHIVE/('geo_'+name)
    p=root/'complete.json';record=file(p)
    cfg=record['setup'];inputs=cfg['input'];context=inputs['context']
    assert cfg['name']==name and cfg['epochs']==22 and len(record['history'])==22
    assert context['reference']==INDEP and context['archive']=='7e367ed10e9752ff08a648c762ade2b92785f9694f7c0602481021bc0c1d4f53'
    assert context['historical']==440770 and context['valid_history']==439274 and context['records']==690658
    assert context['omissions']=='88140a2e7e0c5200e79844989a67206d0bbda5e752d9b5e248cb6131a270c430'
    for script,digest in inputs['software'].items():check(HERE/script,digest)
    x=read(check(root/'e22.npz',record['files']['e22.npz']))
    z=roster()
    eq(x['q'],np.flatnonzero(z['safe']));eq(x['axis'],z['eligible'])
    assert x['valid'].sum()==context['valid_query']==18292
    assert x['orders'].shape==(len(x['q']),len(cfg['heads']),10)
    assert x['probes'].shape==(len(x['q']),50,4) and np.isfinite(x['probes']).all()
    orders={}
    for k,v in zip(cfg['heads'],np.moveaxis(x['orders'],1,0)):
        checkorder(v,x['axis'])
        orders[k]=v[x['valid']]
    return NS(valid=x['valid'],q=x['q'][x['valid']],orders=orders,scores=x['probes'][x['valid']].astype('f'),
         protocol=inputs,entry=dict(source=sha(p),setup=cfg['name'],files=record['files'],
              protein=record['protein'],space=record['space'],seed=cfg['seed'],loss=cfg['weights']))
def benchmark(tag,names):
    ref=None;h=Audit();effects={};direct_terms={};scores={};status={};history={}
    menu=read(check(ARCHIVE/'orders.npz',INDEP),'q','related__late','incoming','earlier__raw_utility',
        'earlier__raw_rank','earlier__raw_sign')
    eq(menu.pop('q'),np.flatnonzero(roster()['safe']))
    ids=np.column_stack(list(menu.values()))
    for name in names:
        d=replay(name)
        if ref is None:
            ref=d
            probes=ids[d.valid];q=d.q
            pair=receptor_masks(h,q,probes)
            cases=conditions(h,q,pair)
            cases['outside_priority']=~np.isin(h.groups[pair.query],[10,20,21])
            cases['outside_kit']=~np.isin(h.groups[pair.query],h.groups[h.acc[0][(h.acc[0]%P==563)&(h.acc[0]<N*P)]//P])
            cases['weak_dense']=h.support[pair.negative]=='501+'
        else:
            eq(q,d.q);assert ref.protocol==d.protocol
        history[name]=d.entry
        scores[name]=conditional_rows(d.scores,pair)
        direct_terms[name]=d.orders
        status[name]={k:h.summary(h.flags(y,q),q)for k,y in d.orders.items()}
    groups=report_conditionals(h,scores,pair,cases)
    retrieval=direct(h,q,direct_terms)
    for name,v in status.items():
        print(name,*(f"{k}={w['map10']:.5f}"for k,w in v.items()),*(v['mixed'][k]for k in ('a10','w10')))
    for s in ('all','novel','outside_priority'):
        y=groups[s]
        ps=y['scores']['sign']
        print(s,y['ligands'],y['pairs'],y['groups'],*[k+'='+str(round(v,5))for k,v in ps['accuracy'].items()])
        print('effects',*[k+'['+','.join(f"{v[m]:.5f}"for m in ('lo','hi'))+']'for k,v in ps['delta'].items()])
    marker=OUT/'geometry/refit'/(tag+'.json')
    report(marker,dict(source=sha(Path(__file__)),conditional=sha(HERE/'molecular_attribution22.py'),
        reference=names[0],program=history,conditions=ref.protocol,mask=sig(ref.valid),receiver=sig(q),
        panel=sig(probes),test=BANK,summary=status,effects=retrieval,measured=groups))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('models',nargs='+')
    run=p.parse_args();benchmark(run.tag,run.models)
