"""Score role-zero H only after the full list and single library have been issued.

These are engineering comparisons, owing to inherited policy calibration
on the full development set. Outputs and historical lists are insulated
from the release service.
"""
from pathlib import Path
import numpy as np
import sys,os,json,time
from io22 import OUT,sha,note,log,load,signed,provenance
from assessment22 import write
ENGINE='55d708b6f5ea78f111b94e7b9db3aa6dd14604436572a17038912b4c2a6f2f6f'
XX=Path(os.environ['XX'])
def support():
    root=XX/'releases'/ENGINE[:16]
    assert sha(root/'SHA256SUMS')==ENGINE
    for line in (root/'SHA256SUMS').read_text().splitlines():
        d,name=line.split('  ',1)
        assert sha(root/name)==d
    os.environ['SCR']=os.environ['XX_SCR']
    sys.path[:0]=[str(root/'native'),str(root),str(root/'independent'),str(root/'admission')]
    import capture_score20 as c
    argv=json.loads((root/'spec.json').read_text())['nCompareF']['args']
    assert len(argv)==9 and argv[::3]==['--historical','--prior','--complete']
    return c,argv

def inputs(name):
    folder=OUT/name
    receipt=folder/'joint.json'
    mark=json.loads(receipt.read_text())
    earlier=signed(folder/'independent.json',mark['parent'])
    assert not mark['activity_labels'] and not earlier['labels'] and mark['role']==earlier['role']==0
    assert mark['n']==earlier['n']==4581 and mark['independent']==earlier['packet']
    assert len(earlier['blocks'])==30 and earlier['historical_policy']
    independent=load(folder/'independent.npz',earlier['packet'])
    features=load(folder/'features.npz',earlier['features'])
    joint=load(folder/'joint.npz',mark['joint'])
    for k in ['q','native']:np.testing.assert_array_equal(independent[k],features[k])
    np.testing.assert_array_equal(independent['q'],joint['q'])
    assert len([k for k in independent if k.startswith('order__')])==59
    return independent,joint,features,earlier,sha(receipt)

def run(name,dest):
    h,j,hx,registration,sig=inputs(name)
    c,v=support()
    offers,past,archive,details=c.load([v[1:3],v[4:6]])
    f,r=c.open_comparison(*v[7:9],'historical')
    assert r['acquisition']=='complete' and r['population_service']==c.E_RELEASE
    assert [b['request']for b in r['blocks']]==[b['request']for b in registration['blocks']]
    for key in ['q','fp','smiles']:
        np.testing.assert_array_equal(h[key],f[key])
        np.testing.assert_array_equal(h[key],past['E_historical'][key])
    base=XX/'results/native'/v[7]
    fx=load(base/'features.npz',r['features'])
    np.testing.assert_array_equal(fx['names'],hx['names'])
    np.testing.assert_array_equal(fx['q'],hx['q'])
    same=(h['native']==f['native'])
    mask=same&(h['native']>=0)
    a=hx['x'][mask];b=fx['x'][mask]
    diff=np.abs(a.astype('d')-b.astype('d'))
    assert np.isfinite(diff).all()
    traits=[dict(field=key,aligned=int(mask.sum()),changed=int((diff[:,i]!=0).sum()),
                maximum=float(diff[:,i].max()),mean=float(diff[:,i].mean()))
            for i,key in enumerate(hx['names'])]
    settings=dict(same_nominees=int(same.all(1).sum()),same_slots=int(same.sum()),matched_feature_cells=int(diff.size),
             exact_numeric=int((diff==0).sum()),largest_numeric_change=float(diff.max()))
    x=c.population()
    np.testing.assert_array_equal(x.q,h['q'])
    assert len(x.q)==4581 and (x.n>0).sum()==3699
    metrics=[];contrasts=[];rankings=[];changes=[]
    def compare(name,u,v,order,score):
        y=order[u];w=order[v]
        pair=c.compare(x,y,w,score[u],score[v])
        changes.append(dict(method=name,left=u,right=v,changed_ranks=int((y[:,:10]!=w[:,:10]).sum()),
                changed_lists=pair['changed_lists'],changed_leader=pair['changed_leader'],
                changed_sets=pair['changed_sets'],affected_groups=pair['affected_groups']))
        for key,item in pair['paired'].items():
            contrasts.append(dict(method=name,left=u,right=v,metric=key,**item))
    def score(name,order):
        ms={}
        for label,y in order.items():
            ms[label]=c.measures(x,y)
            for area,subset in c.panels(x).items():
                row=dict(method=name,route=label,scope=area,**c.summary(x,ms[label],subset))
                metrics.append(row)
                if area=='all':
                    log(name,label,row['map10'],row['weak10'])
                    if name=='registered_dominance'and label in ('archive','F'):
                        exp=.7768004383424092 if label=='archive'else .7766093742624561
                        assert abs(row['map10']-exp)<1.e-12
        return ms
    for name in c.METHODS:
        key='order__'+name
        order={'archive':archive[name][x.q],'E':past['E_historical'][key],'F':f[key],'H':h[key]}
        ms=score(name,order)
        for vref in ('archive','E','F'):compare(name,'H',vref,order,ms)
    name='whole_library'
    order={'H_independent':h['order__registered_dominance_admitted'],
           **{k[7:]:v for k,v in j.items() if k.startswith('joint__')}}
    assert 'previous_prefix'in order
    ms=score(name,order)
    for alternative in list(order)[1:]:compare(name,alternative,'H_independent',order,ms)
    p=OUT/dest;p.mkdir(exist_ok=True,parents=True)
    tables={k:write(p,k,rows)for k,rows in [('metrics',metrics),('paired',contrasts),('differences',changes),('features',traits)]}
    log('H CHECKED',note(p/'summary.json',dict(**provenance(__file__),independent_requests=30,rows=4581,
           technical_diagnostic_only=True,archived_calibration=True,inputs=sig,control=v,issuer=ENGINE,
           tables=tables,checks=settings,issue_cpu_seconds_elapsed=sum(r['seconds']for r in registration['blocks']))))
if __name__=='__main__':run(*sys.argv[1:])
