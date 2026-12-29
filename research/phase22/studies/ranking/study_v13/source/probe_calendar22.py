"""Open development signs only after complete historical projections."""
from prospect_blindpair22 import *
from probe_sense22 import compare,bridge
import gzip
def native(v):
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def open_predictions(name,h):
    root,_=folder(name)
    path=root/'proof.json';assert sha(path)==h
    record=json.loads(path.read_bytes())
    assert not record['evaluation_signs_used']and record['order']=='measure'
    for f,v in record['script'].items():assert sha(Path(__file__).with_name(f))==v
    for k,v in record['inputs'].items():assert PINS[k]==v
    values=data(root/'direct.npz',record['output'],record['fields'])
    for k,v in values.items():assert digest(v)==record['fields'][k]
    assert np.isfinite(values['point']).all()and np.isfinite(values['votes']).all()
    return record,values
def read():
    p=argparse.ArgumentParser()
    p.add_argument('ind');p.add_argument('joint')
    a=p.parse_args()
    cases={'rkAskE':a.ind,'rkAskF':a.joint}
    material=[open_predictions(k,h)for k,h in cases.items()]
    for j,(proof,packet)in enumerate(material):
        assert proof['year']==END and proof['joint']==bool(j)
    # Open historical outcomes after validating both complete forecasts.
    d=registered();b=unpack_annual(END,readout('rkGraphA',d),d)
    q,t=contacts(d,b,'measure');f=b.info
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
    stats={}
    for j,(proof,packet)in enumerate(material):
        mode='ind'if j==0 else'joint'
        EQ(q,packet['rows']);EQ(t,packet['target']);EQ(links((q,t)),packet['ab'])
        result=compare(packet,y,categories,conditions)
        assert result['roster']['mixed']==2664 and result['coverage']['all']['pairs']==4777
        selected=result['results']['offered/all']['estimates']['signed']['duel']
        assert abs(selected['second']-(.899291 if j==0 else .886890))<1.e-6
        stats[mode]=result
        for key in ('all','offered','missing','neither'):
            u=result['results'][key+'/all']['estimates']['signed']['conditional']['scaffold']
            log(mode,key,u['n'],*[round(u[t],6)for t in ('first','second','delta')])
    paired=bridge(material[0][1],material[1][1],y,categories)
    stamps={k:sha(Path(__file__).with_name(k))for k in ['probe_calendar22.py','prospect_blindpair22.py',
            'probe_sense22.py','contest_metrics_late22.py','prospect_duel22.py','prospect_oppose22.py']}
    body=dict(summary=stats,matched=paired,calendar=d.pin,observation=f.control,registrations=cases,
           code=stamps,source=[x for x,_ in material],job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    root,_=folder(os.environ['UNIT']);root.mkdir(parents=True,exist_ok=True)
    path=root/'paired.json.gz'
    payload=json.dumps(body,default=native,allow_nan=False,sort_keys=True).encode()
    atomic(path,lambda handle:handle.write(gzip.compress(payload,mtime=0)))
    log('ready',sha(path),path.stat().st_size)
if __name__=='__main__':read()
