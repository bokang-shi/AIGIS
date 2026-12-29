"""Transitive identity closure over the historical sources and both query clocks.

The frozen assignment has already screened all registered W/B/C/P aliases.
The additional cuts below combine all representative parent keys with the
earlier transitive assignment and a fresh computation of the primary graph.
Unresolved historical representatives always abstain.
"""
from extended_identity22 import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from exposure22 import episodes
from types import SimpleNamespace as NS
def vectors():
    p=EXPAND/'mask.json';doc=file(p)
    assert doc['code']['derived']==sha(HERE/'extended_identity22.py')
    assert doc['aliases']==sha(OUT/'identity/cohorts.json')
    whole=file(OUT/'identity/cohorts.json');all_=read(check(OUT/'identity/cohorts.npz',whole['output']))
    assert whole['script']==doc['code']['screen']==sha(HERE/'identify22.py')
    rows={k:[]for k in all_}
    for i,h in sorted(doc['blocks'].items(),key=lambda x:int(x[0])):
        packet=read(check(EXPAND/'blocks'/f's{int(i):06d}.npz',h))
        assert packet['source'].item()==doc['stamp']
        for name in rows:rows[name].append(packet[name])
    for name in rows:
        a=np.concatenate(rows[name])
        assert len(a)==TOTAL
        t=all_[name];rows[name]=np.concatenate([t[:identities.W],a,t[identities.W:]])
    return rows,doc
def assign():
    x=identities0()
    z=read(check(EARLY/'series/series_wide.npz',identities.WIDE),'broad_index','identity_group')
    original=z['broad_index'];a,b=[bank(k)for k in WHICH]
    address=np.r_[original,a['bank'],b['bank']]
    # Nineteen B representatives also appear in the wider chemistry-only
    # index. They do not appear in the retained C/P assay representatives.
    assert len(address)-len(np.unique(address))==19
    older=x['groups'][address];veto=x['veto'][address]
    assert not veto[len(original):].any()
    assert np.intersect1d(older[:len(original)],older[len(original):]).size==19
    d,meta=vectors();n=len(address);total=n+FULL
    resolved=d.pop('resolved')
    assert len(resolved)==total and np.all(resolved[n:])
    target=np.arange(total,dtype='i4');used=np.flatnonzero(resolved).astype('i4')
    links=[];counts={}
    def connect(name,names,indices):
        order=np.argsort(names,kind='stable')
        tied=names[order[1:]]==names[order[:-1]]
        key=indices[order]
        yes=tied&(key[1:]!=key[:-1])
        left,right=key[1:][yes],key[:-1][yes]
        links.append((left,right))
        counts[name]=int(yes.sum())
    connect('legacy',older,target[:n])
    connect('original',z['identity_group'],target[:len(original)])
    connect('InChI connectivity',d['parent_conn'][used],used)
    for tag,kinds in [('canonical',('exact','carbon','parent')),('Morgan',('morgan','parent_morgan'))]:
        keys=np.concatenate([d[k][used]for k in kinds])
        loc=np.tile(used,len(kinds))
        connect(tag,keys,loc)
        del keys,loc
    # The primary Morgan keys in the older register have already been
    # compared across all sources. Newly normalized variants enter above.
    left,right=[np.concatenate(v)for v in zip(*links)]
    graph=csr_matrix((np.ones(len(left),'i1'),(left,right)),shape=(total,total))
    parts,group=connected_components(graph,directed=False)
    train=group[:n]
    old=np.bincount(train,weights=veto.astype('i4'),minlength=parts)>0
    unresolved=np.bincount(train,weights=(~resolved[:n]).astype('i4'),minlength=parts)>0
    recipients=np.bincount(group[n:],minlength=parts)>0
    withheld=old|unresolved|recipients
    protected=withheld[train]
    assert not np.intersect1d(train[~protected],group[n:]).size
    scaffold=d['murcko']
    yes=resolved&(scaffold!=np.void(bytes(32)))
    active=target[(target>=n)&yes]
    same=yes[:n]&np.isin(scaffold[:n],scaffold[active])
    relative=np.bincount(train,weights=same.astype('i4'),minlength=parts)>0
    strict=protected|relative[train]
    extra=read(check(EXPAND/'mask.npz',meta['packet']),'extra','series')
    assert not (extra['extra']&~protected[identities.W:]).any()
    assert not (extra['series']&~strict[identities.W:]).any()
    original=read(check(EARLY/'completion/episodes.npz',EPISODES),'representative')['representative']
    prev=episodes()
    for j,p in [('disjoint',protected),('series',strict)]:assert not(prev[j]&~p[original]).any()
    # Preserve original row order for optimized graph and chemistry loaders.
    offset=identities.W
    cp=original[~prev['disjoint']]
    assert len(cp)==440770
    assert not np.intersect1d(older[cp],older[offset:]).size
    assert not np.intersect1d(address[cp],address[offset:]).size
    names=['cp','widereg','cross_source']
    slices=[cp,np.arange(offset,offset+W),np.arange(offset+W,n)]
    index=np.concatenate(slices)
    assert len(index)==len(np.unique(index))
    pack=dict(protected=protected[index],strict=strict[index],component=train[index],
        address=address[index],query_component=group[n:])
    result={}
    for name,s in zip(names,slices):
        result[name]=dict(representatives=len(s),eligible=int((~protected[s]).sum()),
            series_excluded=int((~strict[s]).sum()),unique=int(len(np.unique(train[s][~protected[s]]))))
        log(name,result[name])
    packet=EXPAND/'union.npz';npz(packet,**pack)
    report(packet.with_suffix('.json'),dict(inputs=dict(identity=identities.CONSENT,profile=PROFILE,
        screened=sha(EXPAND/'mask.json'),primary=sha(OUT/'identity/eligibility.json'),wide=identities.WIDE,
        sources=PINS),links=counts,sources=result,outcomes_read=False,components=int(parts),
        identities=int(len(np.unique(pack['component'][~pack['protected']]))),
        selected=int((~pack['protected']).sum()),series=int((~pack['strict']).sum()),
        stamps={k:sig(v)for k,v in pack.items()},packet=sha(packet),source=sha(Path(__file__))))
def read_cut():
    p=EXPAND/'union.json';doc=file(p)
    assert doc['source']==sha(Path(__file__))and doc['inputs']['screened']==sha(EXPAND/'mask.json')
    data=read(check(p.with_suffix('.npz'),doc['packet']))
    assert all(sig(v)==doc['stamps'][k]for k,v in data.items())
    assert not np.intersect1d(data['component'][~data['protected']],data['query_component']).size
    return NS(**data,receipt=sha(p),document=doc)
if __name__=='__main__':assign()
