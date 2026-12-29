"""Cross-cohort identity and series exclusions for historical signed comparisons.

Derive eligibility using structures and historical bank indexes only.
No development response is loaded.
"""
from identify22 import *
MAPPING='483f20daf10499ca4730b64947d4df2d3ba8afe4f73f596230546297b54a6e91'
def materials():
    m=read(check(ROOT/'phase15_2026-12-19/molecular/mapping.npz',MAPPING),'raw','cidx')
    f=read(check(MID/'independent/profiles/identity.npz',CONSENT),'groups','veto','safe','fp')
    u=read(check(EARLY/'series/series_wide.npz',WIDE),'broad_index','identity_group','scaffold_group','scaffold_available')
    r=read(check(EARLY/'completion/episodes.npz',EPISODES),'alias','representative','i','t','eligible','y')
    donor=read(check(EARLY.parent/'evaluation/donor_keys.npz',KEYS),'conn','neutral','hfp','scaffold')
    later=read(check(EARLY/'locality/keys.npz',LOCAL),'conn','neutral','radius','eligible')
    eq(f['safe'][:N],later['eligible']);eq(f['safe'][:N],roster()['safe'])
    eq(u['broad_index'],np.r_[m['cidx'],np.arange(len(m['raw']),658360)])
    eq(r['alias'],u['identity_group'][r['representative']])
    return u,r,f,donor,later
def packet():
    receipt=file(FOLDER/'cohorts.json')
    assert receipt['script']==sha(HERE/'identify22.py') and receipt['rows']==[W,N,FULL-N]
    assert receipt['raw']==dict(earlier=EARLIER,later=QUERIES,historical=WIDE)
    path=check(FOLDER/'cohorts.npz',receipt['output'])
    return read(path),receipt['output']
def touch(a,b):
    return np.isin(a,b)
def consolidate():
    u,r,f,donor,later=materials()
    data,pin=packet()
    n=W+FULL
    assert all(len(a)==n for a in data.values())
    addr=u['broad_index'];base=u['identity_group'];ext=f['groups'][addr]
    excluded=f['veto'][addr]
    # Banning one row removes its whole historical component. Includes links
    # via historical W addresses as well as C/P23 connectivity columns.
    def spread(x):
        for _ in range(25):
            if not x.any():return x
            prev=x.copy()
            for g in (base,ext):x=touch(g,g[x])
            if np.array_equal(prev,x):return x
        raise RuntimeError('identity closure')
    rec=dict(source=sha(Path(__file__)),packet=pin,
        inputs=dict(identity=CONSENT,episodes=EPISODES,mapping=MAPPING,later=LOCAL,donor=KEYS),
        unprocessed=[],direct={},components={})
    good=data.pop('resolved');assert good[W:].all()
    for name,i,j in [('history',0,W),('later',W,W+N),('earlier',W+N,n)]:
        rec['unprocessed'].append(int((~good[i:j]).sum()))
    historical_fp=np.array([bytes.fromhex(key.decode())for key in donor['hfp']],'V32')
    query_fp=np.array([hashlib.sha256(x).digest()for x in f['fp'][:,0]],'V32')
    eq(np.array([md.hex().encode() for md in query_fp[:N].tolist()],'S64'),later['radius'])
    data['registered']=np.r_[historical_fp,query_fp]
    rec['different_from_registered']=[int((data['registered'][sl]!=data['morgan'][sl]).sum())for sl in (slice(0,W),slice(W,W+N),slice(W+N,n))]
    veto=excluded.copy();fault=~good[:W];local=np.zeros(FULL,bool)
    hard=np.zeros(W,bool);same=np.zeros(FULL,bool)
    shield={}
    for name,values in data.items():
        x=values[:W];y=values[W:]
        ix=good[:W].copy();iy=np.ones(FULL,bool)
        if name=='murcko':
            ix&=x!=np.void(bytes(32));iy&=y!=np.void(bytes(32))
        first=ix&touch(x,y[:N][iy[:N]])
        last=ix&touch(x,y[N:][iy[N:]])
        affected=iy&touch(y,x[ix])
        overlap=iy[:N]&touch(y[:N],y[N:][iy[N:]])
        early=iy[N:]&touch(y[N:],y[:N][iy[:N]])
        rec['direct'][name]=dict(donor_later=int(first.sum()),donor_earlier=int(last.sum()),unique_donors=int((first|last).sum()),
           affected_later=int(affected[:N].sum()),affected_earlier=int(affected[N:].sum()),
           affected_approved=int((affected&f['safe']).sum()),common_later=int(overlap.sum()),common_earlier=int(early.sum()))
        if name=='murcko':
            hard=first|last;same=affected
        else:
            fault|=first|last;local|=affected
        shield[name]=affected
    raw=np.r_[later['conn'],later['neutral']]
    historical=np.r_[donor['conn'],donor['neutral']]
    old=touch(donor['conn'],raw)|touch(donor['neutral'],raw)
    hit=touch(later['conn'],historical)|touch(later['neutral'],historical)
    rec['older_links']=dict(addresses=int(old.sum()),later=int(hit.sum()),unsafe=int((hit&~f['safe'][:N]).sum()))
    assert not (old&~excluded).any()
    local[:N]|=hit
    # Apply all guard keys jointly. Each progressively stricter study excludes
    # the corresponding historical addresses, not just the directly matched row.
    shared=spread(fault|veto)
    series=spread(shared|hard)
    models=dict(inclusive=np.zeros(W,bool),archival=spread(veto),disjoint=shared,series=series)
    output=dict(query_alias=local,query_series=same,**{'query_'+k:v for k,v in shield.items()})
    for name,ban in models.items():
        ex=ban[r['representative']]
        eq(ex,touch(r['alias'],base[ban]))
        blocked=ex[r['i']]
        output[name]=ex
        rec['components'][name]=dict(addresses=int(ban.sum()),excluded_identities=int(ex.sum()),
            historical_identities=int((~ex).sum()),removed=int(blocked.sum()),removed_positive=int((r['y'][blocked]>0).sum()),
            history=int((~blocked).sum()),mask=sig(ex))
        if name in ('disjoint','series'):
            assert not ((~ban)&(fault|excluded)).any()
            if name=='series':assert not ((~ban)&hard).any()
    rec['queries']=dict(later=int(local[:N].sum()),earlier=int(local[N:].sum()),later_supported=int((local[:N]&f['safe'][:N]).sum()),
       earlier_supported=int((local[N:]&f['safe'][N:]).sum()),later_veto=int((~f['safe'][:N]).sum()),earlier_veto=int((~f['safe'][N:]).sum()))
    path=FOLDER/'eligibility.npz'
    npz(path,**output);rec['output']=sha(path)
    report(FOLDER/'eligibility.json',rec)
    log('cohorts',rec['queries'],'keys',rec['different_from_registered'])
    for k,v in rec['components'].items():log(k,v)
def episodes():
    cert=file(FOLDER/'eligibility.json')
    assert cert['source']==sha(Path(__file__))
    return read(check(FOLDER/'eligibility.npz',cert['output']))
if __name__=='__main__':consolidate()
