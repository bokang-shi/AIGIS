"""Matched 2-D topology, spatial shape and coordinate controls on the original W axis.

The only assay labels loaded here predate the submitted cohort. Molecule IDs
serve solely to join the approved geometry bank and archived role masks.
The historical attribution cohort is disjoint from submitted queries by the
same frozen union of identity, fingerprint and neutral-parent checks.
"""
import os,sys,time,hashlib,json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from condense22 import get,sha,sig,ORD
S=2117
N=18324
DIRECTION='e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'
WIDE='cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1'
BANNED='88140a2e7e0c5200e79844989a67206d0bbda5e752d9b5e248cb6131a270c430'
GATHER='cb5cc4488df862ae3608563693f68242fbd5c0304a3ba026981c15214cda5282'
SOLVER='787ee8c3c19cae92ed46bdf9f6daa2de8f82de16600368aa31ca17589e7dc6fb'
FIELDS={'topology':[0,336],'shape0':[336,672],'moment0':[672,732],
        'shape1':[732,1068],'moment1':[1068,1128],'permuted':[1128,1464]}
def log(*x):print(time.strftime('%FT%TZ',time.gmtime()),*x,flush=True)
def atomic(p,writer):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp'+str(os.getpid()))
    with t.open('wb')as s:writer(s)
    os.replace(t,p)
def write(p,doc):
    raw=(json.dumps(doc,indent=1,sort_keys=True,allow_nan=False)+'\n').encode()
    atomic(p,lambda f:f.write(raw))
def arrays(p,**data):atomic(p,lambda f:np.savez_compressed(f,**data))
def context(base,orders,exclude):
    z=get(base/'direction18.npz',DIRECTION,'eligible','assay_lig','assay_t','assay_e','assay_y',
              'assay_px','assay_year','assay_doc','assay_source')
    x=get(base/'series_wide.npz',WIDE,'identity_group','broad_index','temporal_keep')
    axis=np.flatnonzero(z['eligible']).astype('i2');assert len(axis)==S
    use=x['temporal_keep']&z['eligible'][z['assay_t']]
    lig=z['assay_lig'][use];target=np.searchsorted(axis,z['assay_t'][use])
    address=np.searchsorted(x['broad_index'],lig);np.testing.assert_array_equal(x['broad_index'][address],lig)
    alias=x['identity_group'][address];raw=z['assay_y'][use]
    year=z['assay_year'][use];paper=z['assay_doc'][use]
    assert len(lig)==835271 and year.max()==2023 and np.isin(raw,[0,1]).all()
    key=alias.astype('i8')*S+target
    order=np.lexsort((lig,paper,year,key));start=np.r_[0,np.flatnonzero(np.diff(key[order]))+1]
    accepted=np.minimum.reduceat(raw[order],start)==np.maximum.reduceat(raw[order],start)
    rows=order[start[accepted]]
    identities,i=np.unique(alias[rows],return_inverse=True);i=i.ravel()
    loc=np.lexsort((lig[rows],paper[rows],year[rows],i))
    first=loc[np.r_[0,np.flatnonzero(np.diff(i[loc]))+1]]
    representative=lig[rows[first]].astype('i4')
    t=target[rows].astype('i2');y=(2*raw[rows].astype('i1')-1).astype('i1')
    assert len(identities)==440783 and len(rows)==690905
    assert sig(representative)=='3cedcedb9e55b6c05b47ce64505979d1650c793adf7b8f442fbcbcbcfaae39ef'
    assert sig(i.astype('i4'))=='0bcd854565cde715bdf401581a970afc861bbc8ba5dcc949c83212b8804d7375'
    assert sig(t)=='bd2b933b878e3fe2bc8ac251e9d37872b03d70de4a39fcf9bbaa5cb56590024b'
    assert sig(y)=='c26deb7a19863d9a43138fe175b991ccacca8f1ff0c4623b7de6ccab5510634e'
    banned=np.zeros(len(identities),bool);banned[np.asarray(exclude,'i4')]=True
    assert sig(banned)==BANNED
    use0=~banned[i];rows=rows[use0]
    n=int((~banned).sum());mapped=np.cumsum(~banned)-1
    trial=get(orders,ORD,'eligible','q','related__late','incoming','earlier__raw_utility','earlier__raw_rank','earlier__raw_sign')
    np.testing.assert_array_equal(trial['eligible'],axis)
    q=trial['q'].astype('i4');np.testing.assert_array_equal(np.sort(q),np.delete(np.arange(N),15874))
    menus=np.column_stack([trial[k]for k in ('related__late','incoming','earlier__raw_utility','earlier__raw_rank','earlier__raw_sign')])
    compact=np.searchsorted(axis,menus)
    np.testing.assert_array_equal(axis[compact],menus)
    return NS(n=n,i=mapped[i[use0]].astype('i4'),t=t[use0],y=y[use0],axis=axis,address=representative[~banned],
       record=lig[rows],doc=paper[rows],endpoint=z['assay_e'][use][rows],origin=z['assay_source'][use][rows],
       px=z['assay_px'][use][rows].astype('f'),q=q,menus=menus,compact=compact,submitted=659689+q)
def root(geometry):
    r=Path(os.environ['XXII'])/'results/geometry'/geometry
    here=Path(os.environ['SCR'])/'geometry'/geometry/'bank.npy'
    audit=r/'verified.json'
    note=json.loads(audit.read_bytes())
    assert note['collector']==GATHER and note['solver']==SOLVER
    assert note['fields']==FIELDS and note['axes']['later']==[659689,678013]
    assert sha(here)==note['digest']
    reason=get(r/'axis.npz',note['axis'],'reason')['reason']
    z=np.load(here,mmap_mode='r')
    assert z.shape==(746361,1464)and len(reason)==len(z)and z.dtype==np.float16
    return NS(matrix=z,ok=(reason==0)|(reason==7),both=reason==0,receipt=sha(audit),digest=note['digest'])
def prepare(geometry,exclude):
    d=context(Path(os.environ['XVIII'])/'inputs/fixed',
        Path(os.environ['XX'])/'results/admission/changes_A/ranked/orders.npz',exclude)
    g=root(geometry)
    ids=np.r_[d.address,d.submitted]
    assert np.all(d.address<658360)and len(ids)==len(np.unique(ids))and d.n==440770 and len(d.i)==690658
    mask=g.ok[ids]
    receipt=dict(historical=d.n,records=len(d.i),query=len(d.q),valid_history=int(mask[:d.n].sum()),
        valid_query=int(mask[d.n:].sum()),two_query=int(g.both[d.submitted].sum()),
        direction=DIRECTION,wide=WIDE,omissions=BANNED,reference=ORD,lookup=sig(ids),mask=sig(mask),
        bank=g.digest,archive=g.receipt,code=sha(Path(__file__)))
    return d,g,ids,mask,receipt
def unit(x):return x/np.sqrt(np.einsum('ij,ij->i',x,x).clip(1.e-10))[:,None]
def view(g,ids,n,kind):
    def values(key):
        lo,hi=FIELDS[key];return g.matrix[ids,lo:hi].astype('f')
    if kind=='topology':m=values('topology')
    elif kind=='shape':m=values('shape0')
    elif kind=='permuted':m=values('permuted')
    elif kind=='paired':m=values('shape0')+values('shape1')
    elif kind=='moment':
        m=values('moment0')+values('moment1');m[g.both[ids]]*=.5
        ok=g.ok[ids];mentor=m[:n][ok[:n]]
        val=((m-mentor.mean(0))/mentor.std(0).clip(.05)).clip(-4.,4.)
        val[~ok]=0.
        return unit(val)
    elif kind=='combined':
        a=unit(values('topology'))
        b=unit(values('shape0')+values('shape1'))
        c=view(g,ids,n,'moment')
        m=np.column_stack([a*.78,b,c*.52])
    else:raise ValueError(kind)
    assert np.isfinite(m).all()
    return unit(m)
def trace():
    return dict(version=sys.version,job=os.environ.get('PBS_JOBID'),threads=int(os.environ.get('THREADS','1')))
def directory():return Path(os.environ['XXII'])/'results/ranking/geometry'/os.environ['UNIT']
