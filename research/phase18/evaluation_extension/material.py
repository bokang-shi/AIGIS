"""Read only the corrected development roster, covariates and checkpoint receipts."""
from pathlib import Path
from types import SimpleNamespace as NS
from functools import lru_cache
import csv, hashlib, json, os, sys
import numpy as np

assert __debug__
HERE=Path(__file__).resolve().parent
Z=HERE.parent
A=Path(os.environ.get('AIGIS_RUNTIME',Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'))
D=A/'community'
T=A/'evaluation_extension'
J=A/'publication/journal'
C=Z/'community'
sys.path[:0]=[str(C),str(Z/'evaluation')]
import joint_broad_identity18 as identity
N=21941
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
ID='fa14b4d0bb8a2366457532f3a2445f5c31e3defe5c1d11165276336d22e2bebe'
HISTORY='0fe575233b75f73251b96d4e73be022bd38105afffe81fe7e5e153e6150444b0'
SCREEN='1c79bdb46218745826b420716e73d94f72eeccae53b48b826b059d28c776768a'
PORT='c47bd0073896b6f4110c1cf89dc081b9f555884297b1afc397641b651f09a994'
FIRST='3a1eeddf1e665716907b3e7769d3bd4e2f1a6175e3e970bef47cd19aa56dea78'
EDGES='8a4ef3d30b4ce444f6bea1139551a61775f895f866fdc64df16ac3223267b116'
METRICS='780533694debf0af3b7785b31a5bd70bc9f4f7412731bdd30175dfd7da415b1b'
SEEDS=(4037,10091)
SIZES=(8,32,128,512,2048,8192)
PLACES=(9749,22127,65143,5531)
PINS={}
def sha(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def pin(f,h):
    f=Path(f);assert h==sha(f),f
    PINS[('source/'+f.relative_to(Z).as_posix()) if f.is_relative_to(Z) else f.relative_to(A).as_posix()]=h
    return f
def dig(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def load(f,h=None):return (pin(f,h) if h else f).read_text(encoding='utf8')
def note(f,h=None):return json.loads(load(f,h))
def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise ValueError(x)
def write(f,d):
    f.parent.mkdir(exist_ok=True,parents=True)
    text=json.dumps(d,indent=1,sort_keys=True,ensure_ascii=True,default=clean,allow_nan=False)+'\n'
    if f.exists():assert f.read_bytes()==text.encode(),f
    else:f.write_bytes(text.encode())
def arrays(f,*keys,sl=None):
    with np.load(f,allow_pickle=False) as a:
        return {k:(a[k] if sl is None else a[k][sl].copy()) for k in keys or a.files}
def archive(name,h=None):
    info=note(J/(name+'.json'),h)
    for f,p in info['files'].items():pin(A/f.replace(chr(92),'/'),p)
    return info
@lru_cache(maxsize=1)
def proof():
    portable=archive('community_portable',PORT)
    pin(C/'pack18.py',portable['source'])
    m=note(D/'consensus_stable.json',portable['manifest_sha'])
    pin(C/'portable_graph18.py',m['code'])
    for k,v in m['modules'].items():pin((C if k!='joint_broad_identity18.py' else Z/'evaluation')/k,v)
    for k,v in m['sources'].items():pin(D/k,v)
    issue=archive('community_discrete',m['issue'])
    pin(C/'discrete18.py',issue['code']);pin(C/'library18.py',issue['graph'])
    archive('community_recovery',issue['inputs']);archive('community_edges',EDGES)
    inputs=archive('residual_first',FIRST)['inputs']
    assert inputs['history']==HISTORY and inputs['screen']==SCREEN
    for k in ['early','recent']:archive('residual_measure_'+k,inputs[k])
    for name,h in [('history',HISTORY),('screen',SCREEN)]:
        v=note(A/'renewal'/(name+'.json'),h)
        for k,y in v['files'].items():pin(A/'renewal'/k,y)
    hist=note(A/'renewal/history.json',HISTORY)
    for k in ['registry/forward_union/chronology.npz','registry/full/axis.npz']:pin(A/k,hist['pins'][k])
    pin(A/'evaluation/publication_guard18.npz',GUARD);pin(A/'evaluation/offaxis_identity.npz',ID)
    pin(C/'validation/metrics.tsv',METRICS)
    for name,h in hist['panels'].items():pin(A/'evaluation'/(name+'.npz'),h)
    return hist,m,issue
def rows():
    proof()
    x=arrays(A/'registry/forward_union/chronology.npz','origin','arm','first','last','test','component','train')
    i=np.flatnonzero(x['test'])
    assert len(i)==N and not x['train'][i].any() and (x['first'][i]==2025).all() and (x['last'][i]==2025).all()
    assert not np.intersect1d(x['component'][x['first']<=2024],x['component'][i]).size
    r=NS(**{k:v[i] for k,v in x.items()},row=i)
    assert r.arm.sum()==471 and len(r.arm)==21941
    return r
def guards(name):
    p='conservative_'+name+'_'
    keys=['query_keep','pair_keep','report_keep']
    vals=arrays(A/'evaluation/publication_guard18.npz',*[p+k for k in keys])
    flags=[vals[p+k] for k in keys]
    if name=='offaxis':
        extra=arrays(A/'evaluation/offaxis_identity.npz',*['identity_'+k for k in keys])
        for x,k in zip(flags,keys):x&=extra['identity_'+k]
    return flags
def registration(r,name):
    """Preselect admissible row and report addresses before any sign lookup."""
    p=A/'evaluation'/(name+'.npz')
    u=arrays(p,'year','q_year_max','q','first','last','report_doc','report_pair','report_year','doc_id')
    loc=np.flatnonzero(r.arm==(name=='offaxis'));o=r.origin[loc]
    keep,ok,events=guards(name);assert keep[o].all() and (u['year'][o]==2025).all() and (u['q_year_max'][o]==2025).all()
    idx=np.full(len(keep),-1,'i4');idx[o]=loc
    q=idx[u['q']];sel=(q>=0)&ok
    accepted=np.flatnonzero(sel);link=u['report_pair'];records=sel[link]&events
    assert (u['first'][sel]==2025).all() and (u['last'][sel]==2025).all() and (u['report_year'][sel[link]]==2025).all()
    assert np.array_equal(np.unique(q[sel]),loc) and np.array_equal(np.unique(link[records]),accepted)
    doc=u['doc_id'][u['report_doc'][records]].astype('U')
    assert (doc!='').all()
    return NS(path=p,loc=loc,origin=o,q=q[sel],pairs=accepted,record=records,doc=doc,j=np.searchsorted(accepted,link[records]))
def data():
    r=rows();r.stable=arrays(D/'stable.npz')
    s=slice(-N,None)
    x=arrays(A/'renewal/queries.npz','row','packed','slate','group','fold',sl=s)
    assert np.array_equal(r.stable['row'],r.row) and np.array_equal(r.row,x['row']) and (x['fold']==-1).all()
    assert np.array_equal(r.component,x['group'])
    r.fp=x['packed'];r.slate=x['slate'];r.raw=np.empty(N,'U14');r.neutral=np.empty(N,'U14')
    r.ids=arrays(A/'renewal/neighbour.npz','real_id',sl=s)['real_id']
    r.known=arrays(A/'renewal/update.npz','known')['known']
    assert r.known.sum()==1593 and dig(r.known)==proof()[1]['support']
    docs=[];members=[];scaf=np.empty(N,dtype=object)
    for name in ['offaxis','supported_late']:
        a=registration(r,name);v=arrays(a.path,'five','conn','neutral','scaffold')
        assert np.array_equal(v['five'][a.origin],r.fp[a.loc])
        r.raw[a.loc]=v['conn'][a.origin];r.neutral[a.loc]=v['neutral'][a.origin]
        scaf[a.loc]=v['scaffold'][a.origin].astype('U');del v
        docs.append(a.doc);members.append(a.q[a.j])
    r.paper=identity.groups(N,[(np.concatenate(members),np.concatenate(docs))])
    assert (scaf!='').all()
    r.scaffold=identity.code(scaf)
    r.token=np.array([hashlib.sha256(a.tobytes()+b.tobytes()).digest() for a,b in zip(r.slate.astype('<i2'),r.ids.astype('<i2'))],dtype='V32')
    r.rep,r.group=canonical(r,np.arange(N))
    assert np.array_equal(r.component[r.rep][r.group],r.component)
    r.study=identity.groups(N,[(np.arange(N),r.group),(np.arange(N),r.paper)])
    assert np.unique(r.study).size<=np.unique(r.paper).size
    return r
def canonical(r,idx):
    s=idx[np.argsort(r.token[idx],kind='stable')]
    keep,group,_=identity.canonical(r.fp[s],r.raw[s],r.neutral[s])
    labels=np.full(N,-1,'i4');labels[s]=group
    return s[keep].astype('i4'),labels
if __name__=='__main__':
    r=data()
    print('chemistry representatives',len(r.rep),'paper',np.unique(r.paper).size,'paper/alias',np.unique(r.study).size,'scaffold',np.unique(r.scaffold).size,'components',np.unique(r.component).size,flush=True)
    print('study changes',len(np.unique(r.paper[r.paper!=r.paper[r.rep[r.group]]])),flush=True)
