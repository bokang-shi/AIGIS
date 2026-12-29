"""Join every signed historical contrast to its two contributing assay records.

The historical donor is a deduplicated identity component. Exact ligand,
source, document and endpoint equality are recorded separately. A stronger
sensitivity requires agreement in all four dimensions and both numeric
values. The signed original assay records alone determine chronology.
"""
from isomer_experts22 import inputs
from site_prob22 import LOCATION,ORIGIN
from proof22 import dated,PROFILE
from vault import *
from identify22 import WIDE
from types import SimpleNamespace as NS
VOLUME=LOCATION/'dates'
def merge():
    d,h=inputs();assert h==ORIGIN
    u=dated()
    lhs,rhs=np.divmod(np.repeat(d.pair,np.diff(d.ptr)),P)
    code=u.representative[u.i].astype('i8')*P+u.target
    r=np.argsort(code)
    assert np.min(np.diff(code[r]))>=1
    def join(target):
        want=d.molecule.astype('i8')*P+target
        i=r[np.searchsorted(code[r],want)]
        eq(code[i],want)
        return i
    left=join(lhs);right=join(rhs)
    eq(u.label[left],d.polarity);eq(u.label[right],-d.polarity);eq(u.i[left],u.i[right])
    day=np.maximum(u.year[left],u.year[right])
    assert np.all((day>=1800)&(day<=2023))
    exact=(u.ligand[left]==u.ligand[right])
    paper=(u.doc[left]==u.doc[right])
    source=(u.source[left]==u.source[right])
    endpoint=(u.e[left]==u.e[right])
    numeric=np.isfinite(u.px[left])&np.isfinite(u.px[right])
    direct=exact&paper&source&endpoint
    same=direct&numeric
    panel=np.column_stack((left,right))
    out=dict(day=day,direct=direct,numeric=numeric,complete=same,paper=paper,source=source,exact=exact,endpoint=endpoint,
      representative=(u.ligand[panel]==d.molecule[:,None]).all(1),
      **{k:getattr(u,k)[panel]for k in ('entry','doc','e','year','px','ligand')})
    assert not np.any(u.entry[left]==u.entry[right])
    guard()
    npz(VOLUME/'trust.npz',**out)
    report(VOLUME/'trust.json',dict(signed=PROFILE,source=sha(Path(__file__)),provenance=sha(HERE/'proof22.py'),
        historical=EPISODES,dual=WIDE,panel=h,output=sha(VOLUME/'trust.npz'),
        ligands=int(len(np.unique(d.molecule))),rows=len(day),range=[int(day.min()),int(day.max())],
        documents=int(len(np.unique(out['doc']))),pairs=len(d.pair),fields={k:sig(v)for k,v in out.items()},
        counts={k:np.sum(v)for k,v in out.items()if v.dtype==bool}))
def trusted():
    p=VOLUME/'trust.json';doc=file(p)
    check(HERE/'proof22.py',doc['provenance']);check(HERE/'site_history22.py',doc['source'])
    assert doc['signed']==PROFILE and doc['panel']==ORIGIN and doc['historical']==EPISODES
    v=read(check(p.with_suffix('.npz'),doc['output']))
    for k,h in doc['fields'].items():assert sig(v[k])==h
    return NS(**v),sha(p)
if __name__=='__main__':merge();print(file(VOLUME/'trust.json')['counts'])
