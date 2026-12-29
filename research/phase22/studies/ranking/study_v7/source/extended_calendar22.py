"""Construct a known-date sensitivity mask without assigning missing publication dates.

The registered profile row is the unit of exclusion. Every contributing W
molecule must have a non-missing last compound-record year and every B
exposure must have a dated document. This tests sensitivity to missing dates
without pretending that a W molecule date is an exact assay date.
"""
from extended_dates22 import *
from extended_atoms22 import D
def build():
    v=selected();x=v.x
    z=roster();axis=z['eligible']
    lookup=read(check(DOMAIN/'identity.npz',PROVENANCE['independent']),'groups','veto')
    group=lookup['groups']
    master=np.full(int(group.max())+1,-1,'i4')
    master[group[v.r.address[v.rows]]]=v.rows
    assert len(np.unique(group[v.r.address[v.rows]]))==len(v.rows)
    a=read(check(MOL15/'mapping.npz',PROVENANCE['assay']),'y','raw')
    b=read(check(MOL15/'w_input/observations.npz',PROVENANCE['observations']),'y','raw')
    w=read(check(BREADTH/'table.npz',PROVENANCE['table']),'y1')['y1']
    missing=np.zeros(len(x.source),bool)
    latest=np.zeros(len(x.source),'i2')
    def add(index,date):
        assert np.all((date<=2023)|(date==32767))
        np.logical_or.at(missing,index,(date<=0)|(date==32767))
        np.maximum.at(latest,index,date.astype('i2'))
    # For each C/P23 label, retain the signed observation actually used.
    u=dated();good=~episodes()['disjoint']
    seen=good[u.i]
    add((np.cumsum(good)-1)[u.i[seen]],u.year[seen])
    def accepted(addr,target):
        index=master[group[addr]]
        return (~lookup['veto'][addr])&(index>=CP)&np.isin(target,axis)
    aux=a['y'][accepted(a['y'][:,0],a['y'][:,2])]
    assert np.all(aux[:,1]==2)
    add(master[group[aux[:,0]]],years_b(a,aux))
    links=b['y'][accepted(BASE+b['y'][:,0],b['y'][:,1])]
    add(master[group[BASE+links[:,0]]],w[b['raw'][links[:,0]]])
    # The previous audit covers all retained raw addresses, including
    # opposed source rows that were dropped at label consolidation.
    cert=file(D/'origins.json');hold=read(check(D/'origins.npz',cert['address']))
    eq(v.rows,hold['selected']);eq(np.unique(np.r_[aux[:,0],BASE+links[:,0]]),hold['donor'])
    assert not ((latest==0)&~missing&v.selected).any()
    assert latest[:CP].max()<=2023 and not missing[:CP].any()
    results={};kept={}
    for name,mask in [('documented',~missing),('through19',~missing&(latest<=2019))]:
        allow=v.selected&mask
        records=allow[x.i]
        kept[name]=np.flatnonzero(allow)
        d=dict(accepted=int(allow.sum()),sources=np.bincount(x.source[allow]).tolist(),
               active=int((records&(x.y>0)).sum()),weak=int((records&(x.y<0)).sum()),
               unsigned=int((records&(x.y==0)).sum()),quantified=int((x.numeric&records).sum()),
               ids=sig(kept[name]),last=int(latest[allow].max()))
        results[name]=d;print(name,d)
    p=D/'dated.npz';npz(p,**kept)
    report(p.with_suffix('.json'),dict(source=sha(Path(__file__)),dates=sha(D/'origins.json'),
           screen=sha(D/'expanded_audit.json'),guard=v.r.receipt,arms=results,packet=sha(p)))
if __name__=='__main__':build()
