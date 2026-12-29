"""Authenticate the historic strict specialist and derive fresh-scaffold strata.

Use only historical training assignments, structure keys and development
group membership to form the evaluation masks. No evaluation sign is read.
The 2023 source and its aliases are also screened as a conservative superset.
"""
from vault import *
CTRL=OUT/'retrospective/selectivity/assessment'
ANTI='682b26fcf01b1187afea0ade5b05516b8a7e8ce348afae4a406e98e0e0569b28'
STATIC='dc9ce0204f8494b4bdb07a024f4f9bb36665c9768ab446ad74e68432d78977bd'
FILTER='94bb46659f2cd758fc4e27a53f93bf45d72204fc40a2902b9d5aa9854b10dd3f'
STRICT='0cfbe29dd0e145a5f28efb0c33a6d527033ac30e1b4651eb92fcd1633f64a4b5'
def run():
    origin=OUT/'identity'
    eligibility=file(check(origin/'eligibility.json',STATIC))
    clean=read(check(origin/'eligibility.npz',eligibility['output']),'disjoint','query_alias')
    q=np.flatnonzero(roster()['safe'])
    group=roster()['groups'][q]
    assert not clean['query_alias'][q].any()
    inputs=read(check(EARLY/'completion/episodes.npz',EPISODES),'i','t','alias','representative','y')
    restricted=file(check(OUT/'opposition/delivered/strict/run.json',STRICT))
    assert restricted['exposure']==STATIC
    hist=restricted['input'];assert hist['omit']is None and hist['validation']==False
    keep=~clean['disjoint'];i=inputs['i'];label=inputs['y'];owners=len(keep)
    active,weak=[np.flatnonzero(keep[i]&(label*s>0))for s in (1,-1)]
    a,b=[np.bincount(i[t],minlength=owners)for t in (active,weak)]
    eligible=np.flatnonzero((a>0)&(b>0))
    assert sig(eligible)==hist['identity']and len(eligible)==hist['identities']
    n=a[eligible]*b[eligible];j=np.repeat(np.arange(len(n)),n)
    slot=np.arange(len(j))-np.repeat(n.cumsum()-n,n)
    first=active[np.searchsorted(i[active],eligible)[j]+slot//b[eligible][j]]
    second=weak[np.searchsorted(i[weak],eligible)[j]+slot%b[eligible][j]]
    eq(i[first],i[second])
    assert len(j)==hist['pairs']and sig(np.column_stack((first,second)))==hist['records']
    structure=file(origin/'cohorts.json')
    assert structure['output']==eligibility['packet']
    base=read(check(origin/'cohorts.npz',structure['output']),'murcko','resolved')
    historical=structure['rows'][0]
    assert historical==481044 and base['resolved'].all()
    skeleton=base['murcko'];receiver=skeleton[historical:][q];nonempty=receiver!=np.void(bytes(32))
    rep=inputs['representative'];assert len(rep)==len(keep)
    # Construct a superset of all historical assay contributors, with
    # the exact selected expanded training index checked independently.
    inspect=OUT/'retrospective/inspection'
    audit=file(check(inspect/'expanded_audit.json',ANTI))
    assert audit['cohorts']['all_sources']['any']==0
    supplemental=file(check(OUT/'broad_screen/mask.json',FILTER))
    joined=file(check(inspect/'coalesced.json',audit['coalesced']))
    def collect(path,record):
        result=[]
        for address,h in sorted(record['blocks'].items(),key=lambda item:int(item[0])):
            p=path/'blocks'/f's{int(address):06d}.npz'
            y=read(check(p,h),'murcko','resolved')
            result.append(y['murcko'])
        return np.concatenate(result)
    extra=collect(OUT/'broad_screen',supplemental)
    alias=collect(inspect/'coalesced',joined)
    assert len(alias)==185143 and len(extra)==sum(supplemental['shape'])
    available=np.r_[skeleton[rep[keep]],extra]
    indexes=file(check(inspect/'origins.json',audit['raw']))
    selected=read(check(inspect/'origins.npz',indexes['address']),'selected')['selected']
    assert len(selected)==934782
    assert np.unique(selected).size==len(selected)and selected.min()>=0 and selected.max()<len(available)
    donor=available[selected]
    fit=file(check(OUT/'retrospective/common/e19.json',audit['study']))['protocol']['input']
    split=int(keep.sum())
    code=selected+(selected>=split).astype(selected.dtype)*N
    assert fit['train']==sig(code)
    strict=skeleton[rep[eligible]]
    masks={};details={}
    for name,k in [('strict',strict),('graph',np.r_[donor,alias]),
                   ('combined',np.r_[strict,donor,alias]),('broad',np.r_[skeleton[:historical],extra,alias])]:
        blocked=np.isin(receiver,k)&nonempty
        known=nonempty&~blocked
        whole=~np.isin(group,group[~known])
        assert not np.isin(receiver[known],k).any()
        assert not np.intersect1d(group[whole],group[~whole]).size
        masks[name]=known;masks[name+'_whole']=whole
        details[name]=dict(historical=len(k),nonempty=nonempty.sum(),known_overlap=blocked.sum(),
            novel=known.sum(),whole=whole.sum(),groups=len(np.unique(group[whole])),index=sig(k))
    mask=CTRL/'series.npz';assert not mask.exists()
    npz(mask,q=q,**masks)
    run=mask.with_suffix('.json')
    report(run,dict(source=sha(Path(__file__)),strict=STRICT,aliases=ANTI,additions=FILTER,inputs=STATIC,
           records=hist,exposure=eligibility['components']['disjoint'],historical=structure['output'],
           mask=sha(mask),keys={k:sig(v)for k,v in masks.items()},details=details,
           unprocessed=eligibility['unprocessed'],eligible=len(q),molecular_owner_overlap=0))
    print(sha(run),details)
if __name__=='__main__':run()
