"""Full common-query comparison with earlier molecular sign specialists."""
from vault import *
from probe_sense22 import compare,bridge
import argparse,gzip
TARGET=OUT/'retrospective/selectivity'
SUITE=OUT/'corroboration/measure'
def predictions(name):
    root=ARCHIVE/('multiyear_'+name)
    p=root/'proof.json';v=file(p)
    for k,h in v['script'].items():check(HERE/k,h)
    assert v['order']=='measure'and v['year']==2024 and not v['evaluation_signs_used']
    for key,h in v['inputs'].items():
        check(ARCHIVE/('multiyear_'+key)/('forecast.json'if 'Duel'in key else'estimates.json'),h)
    z=read(check(root/'direct.npz',v['output']))
    for k,h in v['fields'].items():assert sig(z[k])==h
    return z,sha(p)
def scorers():
    references={};u={}
    m=TARGET/'keys.json';doc=file(m);root=sha(m)
    key=read(check(m.with_suffix('.npz'),doc['packet']))['address']
    assert sig(key)==doc['keys']
    for label,source in [('graph','common'),('graph_chemical','chemical'),('graph_documented','documented'),
            ('graph_core','core'),('graph_transfer','transfer')]:
        p=TARGET/(source+'.json');card=file(p)
        assert card['input']==root
        check(HERE/'extended_replay22.py',card['source'])
        a=read(check(p.with_suffix('.npz'),card['files']))['values']
        assert sig(a)==card['rows'] and a.shape==(len(key),8)
        u[label]=a[:,2].astype('f8')
        if label=='graph':u['combined']=u[label]+.50*a[:,6].astype('f8')
        references[source]=sha(p)
    p=TARGET/'response.json';card=file(p)
    assert card['inputs']['address']==root
    check(HERE/'extended_response22.py',card['source'])
    check(HERE/'portable/signed_tail22.py',card['module'])
    check(OUT/'portable/tail_weights.json',card['signature'])
    file0=check(p.with_suffix('.npz'),card['file'])
    k=read(file0,'keys')['keys'];assert sig(k)==card['keys']
    ix=np.searchsorted(k,key)
    eq(k[ix],key)
    assays=[]
    for kind in ('aligned','therapy','strict','full'):
        a=read(file0,kind)[kind]
        assert sig(a)==card['models'][kind]['values']
        u['tail_'+kind]=a[ix,0].astype('f8')
        assays.append(u['tail_'+kind])
        if kind=='strict':u['tail_dose']=a[ix,1].astype('f8')
    u['paired']=np.mean(assays,axis=0)
    u['historical']=.5*(u['tail_strict']+u['graph'])
    references['tail']=sha(p)
    return key,u,references
def run(tag,labels):
    start={};pins={}
    for name in labels:start[name],pins[name]=predictions(name)
    listed,table,related=scorers()
    z=roster();q=np.flatnonzero(z['safe']);axis=z['eligible']
    for packet in start.values():
        key=q[packet['rows']].astype('i8')*P+axis[packet['target']]
        eq(listed,key)
    # No learner is fitted in this script. Open the signs only after both
    # the historical specialists and the new pair forecasts are validated.
    b=read(check(EARLY/'bank_later.npz',OBS),'pos','neg','fold','groups','sim')
    r=np.isin(listed,b['pos']);w=np.isin(listed,b['neg']);assert np.all(r^w)
    y=r.astype('i1')-w.astype('i1')
    groups=dict(chemistry=b['groups'][q],library=b['fold'][q]);s=b['sim'][q]
    conditions=dict(low=s<.5,distant=s<.4,near=s>=.6,outside=~np.isin(groups['chemistry'],[2,7,27,78]))
    conditions.update({f'role{k}':groups['library']==k for k in range(4)})
    results={}
    for name,p in start.items():
        v=compare(p,y,groups,conditions,table)
        assert v['roster']['mixed']==6119 and v['coverage']['all']['pairs']==10753
        row=v['results']['all/all']['estimates']
        assert abs(row['combined']['duel']['second']-.835656)<1.e-6
        assert abs(row['historical']['duel']['second']-.835641)<1.e-6
        cols=('conditional','signed','blend','combined','blend_graph','blend_combined','historical','blend_historical')
        log(name,*[round(row[x]['duel']['second'],6)for x in cols])
        results[name]=v
    paired={};keys=list(labels)
    for key in range(len(keys)):
        for j in range(key+1,len(keys)):
            a,b=keys[key],keys[j]
            paired[a+'__'+b]=bridge(start[a],start[b],y,groups)
    record=dict(program=sha(Path(__file__)),analysis=sha(HERE/'probe_sense22.py'),clusters=sha(HERE/'contest_metrics_late22.py'),
            scores=pins,comparators=related,key=sig(listed),bank=OBS,selectivity=results,paired=paired)
    SUITE.mkdir(exist_ok=True,parents=True)
    path=SUITE/(tag+'.json.gz')
    def native(v):
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v))
    payload=json.dumps(record,allow_nan=False,sort_keys=True,default=native).encode()
    atomic(path,lambda f:f.write(gzip.compress(payload,mtime=0)))
    log(tag,sha(path),path.stat().st_size)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('jobs',nargs='+');x=p.parse_args()
    run(x.tag,x.jobs)
