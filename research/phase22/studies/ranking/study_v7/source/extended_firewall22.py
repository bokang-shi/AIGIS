"""Post-fit recheck of all donor contributors against both submitted cohorts.

No model follows this audit until it passes. Each chemistry edge is checked
both directly and through transitive closure. The W and B contributors
include aliases hidden behind an averaged training label, even when their
structures were not retained as input representatives.
"""
from extended_atoms22 import D,extra
from extended_dates22 import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
KEYS='770adcebdc7f9d377aa3495aee953cc93204269205b7832870be5db37e793095'
PRIMARY='43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'
WIDE_B='8f5d06ca013af21d19dd449e20e0b6312dc8865469db5af20c92e1a8008a0924'
def address():
    q=read(check(EARLY/'series/series_wide.npz',identities.WIDE),'broad_index','identity_group')
    l=identities.W
    raw=np.r_[q['broad_index'],*(bank(k)['bank']for k in WHICH),extra()]
    position=read(check(EARLY/'completion/episodes.npz',EPISODES),'representative')['representative']
    direct=position[~episodes()['disjoint']]
    mapped=np.r_[direct,np.arange(l,l+TOTAL)]
    info=file(D/'origins.json');x=read(check(D/'origins.npz',info['address']))
    used=x['selected']
    z=read_cut()
    eq(raw[mapped],z.address)
    flag=np.zeros(len(raw),bool)
    flag[mapped[used]]=True;flag[l+TOTAL:]=True
    assert np.isin(x['donor'],raw[flag]).all()
    assert len(np.unique(raw[flag]))==len(used)+len(extra())
    fit=used+(used>=CP).astype(used.dtype)*N
    trained=file(OUT/'retrospective/common/e19.json')['protocol']['input']
    assert trained['train']==sig(fit)and trained['guard']==z.receipt
    assert trained['receiver']==sig(CP+np.flatnonzero(roster()['safe']).astype('i4'))
    assert trained['records']==info['records']
    assert not np.isin(fit,CP+np.arange(N)).any()
    return NS(raw=raw,used=used,mapped=mapped,flag=flag,historical=q['identity_group'])
def chemistry(n):
    v,_=vectors()
    extra0=file(D/'coalesced.json')
    check(HERE/'extended_atoms22.py',extra0['inputs']['source'])
    assert extra0['keys']==sig(extra())
    temp={k:[]for k in v}
    for i,h in sorted(extra0['blocks'].items(),key=lambda x:int(x[0])):
        z=read(check(D/'coalesced/blocks'/f's{int(i):06}.npz',h))
        assert z['source'].item()==extra0['snapshot']
        for k in v:temp[k].append(z[k])
    for k in v:
        v[k]=np.concatenate([v[k][:-FULL],*temp[k],v[k][-FULL:]])
        assert len(v[k])==n+FULL
    return v
def signals(raw):
    primary=read(check(ROOT/'phase12_expansion_2026-12-16/mammal34/permitted_keys.npz',KEYS),'key')['key']
    older=read(check(EARLY.parent/'evaluation/donor_keys.npz',identities.KEYS),'conn','neutral')
    align=read(check(MOL15/'mapping.npz',PROVENANCE['assay']),'raw','cidx')
    z=read(check(BREADTH/'table.npz',PROVENANCE['table']),'key')['key']
    mapping=read(check(MOL15/'w_input/observations.npz',MAPPING),'raw')['raw']
    names=np.column_stack([np.concatenate([primary[align['raw'],j],older[k][246571:],z[mapping]])for j,k in enumerate(('neutral','conn'))])
    names[names[:,0]==b'',0]=names[names[:,0]==b'',1]
    assert names.shape==(1401655,2)and not np.any(names==b'')
    # Preserve source-specific aliases of the permitted C inventory.
    links=np.full(BASE,-1,'i4')
    links[align['cidx']]=np.arange(len(align['cidx']))
    where=links[raw.clip(max=BASE-1)]
    has=(where>=0)&(raw<BASE)
    keys=np.column_stack([older[k][where[has]]for k in ('neutral','conn')])
    return names[raw],np.flatnonzero(has),keys
def packed(raw,q):
    # Recheck the original stored R2 against all distinct query clocks and
    # the two independent parent variants. Avoid reading the other views.
    seen=set(np.ascontiguousarray(q).reshape(-1,256).view('V256').ravel().tolist())
    result=np.zeros(len(raw),bool)
    for name,h,start,key in [('molecular/packed.npy',PRIMARY,0,raw<BASE),('evidence/broadfp.npy',WIDE_B,BASE,raw>=BASE)]:
        data=np.load(check(ROOT/'phase16_2026-12-20/core'/name,h),mmap_mode='r')
        pos=np.flatnonzero(key)
        for j in range(0,len(pos),4096):
            z=pos[j:j+4096]
            x=np.ascontiguousarray(data[raw[z]-start,0]).view('V256').ravel()
            result[z]=[v in seen for v in x.tolist()]
        del data
    return result
def audit():
    spec=file(D/'audit_q.json');check(HERE/'extended_query22.py',spec['program'])
    submitted=read(check(D/'audit_q.npz',spec['file']))
    z=address()
    n=len(z.raw);total=n+FULL
    older=identities0()
    groups=older['groups'][z.raw]
    prior=older['veto'][z.raw]
    assert not prior[z.flag].any()
    # Direct raw-source overlap outside any precomputed component graph.
    same=packed(z.raw,submitted['bits'])
    log('addresses',n,z.flag.sum(),'packed direct',int(same[z.flag].sum()))
    x=chemistry(n)
    active=x.pop('resolved')
    assert active[n:].all()
    where=np.flatnonzero(active).astype('i4')
    recipient=np.arange(n,total,dtype='i4')
    edges=[];sizes={}
    def pair(tag,fields,loc):
        order=np.argsort(fields,kind='stable')
        a,b=order[:-1],order[1:]
        keep=(fields[a]==fields[b])&(loc[a]!=loc[b])
        edges.append((loc[a[keep]],loc[b[keep]]));sizes[tag]=int(keep.sum())
        log('joined',tag,sizes[tag])
    pair('registry',groups,np.arange(n,dtype='i4'))
    pair('legacy',z.historical,np.arange(len(z.historical),dtype='i4'))
    # Newly recomputed connected parents, including secondary contributors.
    raw_names,owners,variant=signals(z.raw)
    connectivity=np.r_[x['parent_conn'][where],raw_names.ravel(),variant.ravel(),submitted['keys'].ravel()]
    address0=np.r_[where,np.repeat(np.arange(n),2),np.repeat(owners,2),np.repeat(recipient,submitted['keys'].shape[1])].astype('i4')
    assert (connectivity!=b'').all()
    hits=np.isin(connectivity,submitted['keys'])
    direct_conn=np.bincount(address0[hits],minlength=total)>0
    pair('connectivity',connectivity,address0)
    del connectivity,address0,hits,raw_names,variant
    for tag,kinds in [('canonical',('parent','exact','carbon')),('fingerprint',('parent_morgan','morgan'))]:
        fields=np.concatenate([x[k][where]for k in kinds])
        loc=np.tile(where,len(kinds))
        if tag=='fingerprint':
            extra_hashes=np.asarray([hashlib.sha256(v).digest()for v in submitted['bits'][:,2]],'V32')
            fields=np.r_[fields,extra_hashes];loc=np.r_[loc,recipient]
        pair(tag,fields,loc)
        for k in kinds:del x[k]
        del fields,loc
    left,right=[np.concatenate(v)for v in zip(*edges)]
    adj=csr_matrix((np.ones(len(left),'i1'),(left,right)),shape=(total,total))
    parts,component=connected_components(adj,directed=False)
    train=component[:n]
    rows=z.mapped[z.used]
    equiv=(np.bincount(component[n:],minlength=parts)>0)[train]
    cut=~active[:n]
    unprocessed=(np.bincount(train[cut],minlength=parts)>0)[train]
    legacy=(np.bincount(train[prior],minlength=parts)>0)[train]
    affected=equiv|unprocessed|legacy|direct_conn[:n]|same
    counts={}
    for label,idx in [('all_sources',z.flag),('fit',rows),('omitted_sources',~z.flag),
                       ('dated',rows[rows<identities.W]),('W',rows[(rows>=identities.W)&(rows<identities.W+W)]),
                       ('B',rows[rows>=identities.W+W]),('aliases',np.arange(identities.W+TOTAL,n))]:
        counts[label]=dict(size=len(train[idx]),groups=len(np.unique(train[idx])),unresolved=int(cut[idx].sum()),
              unresolved_component=int(unprocessed[idx].sum()),legacy_veto=int(legacy[idx].sum()),
              direct_conn=int(direct_conn[:n][idx].sum()),direct_fp=int(same[idx].sum()),
              linked=int(equiv[idx].sum()),any=int(affected[idx].sum()))
        log(label,counts[label])
    cross=np.unique(component[n:][np.isin(component[n:],train[z.flag])])
    risk=np.isin(component[n:],cross)
    qindex=read(check(EARLY/'bank_dev.npz',BANK),'pos','neg','q')
    eq(qindex['q'],np.arange(FULL))
    exact={k:int(risk[qindex[k]//P].sum())for k in ('pos','neg')}
    path=D/'expanded_audit.npz'
    npz(path,components=train[z.mapped],unsafe=affected[z.mapped],receivers=component[n:])
    report(path.with_suffix('.json'),dict(source=sha(Path(__file__)),coalesced=sha(D/'coalesced.json'),
          raw=sha(D/'origins.json'),receiver=sha(D/'audit_q.json'),digest=sha(path),
          program=sha(HERE/'extended_cut22.py'),study=sha(OUT/'retrospective/common/e19.json'),
          key_sources=[KEYS,PRIMARY,WIDE_B,identities.CONSENT,identities.KEYS],cohorts=counts,
          links=sizes,conflicting_queries=int(risk.sum()),potential_conflicting_pairs=exact,
          strings=spec['variants'],events=BANK))
    log('queries',int(risk.sum()),exact)
if __name__=='__main__':audit()
