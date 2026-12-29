"""Reconstruct all retained assay channels independently from pre-expansion records.

W activity and unopposed weak flags derive from a ChEMBL 34 extract. The
year on that extract describes available compound records. It cannot date
an individual W assay. The exposure-only B source has a selected activity
and document join. Only C/P23 provides the signed quantitative channel.
"""
from extended_labels22 import *
MOL15=ROOT/'phase15_2026-12-19/molecular'
BROAD12=ROOT/'phase12_expansion_2026-12-16/broad'
BREADTH=ROOT/'phase13_2026-12-18/competition/outputs/breadth'
DOMAIN=MID/'independent/profiles'
PROVENANCE=dict(broad_selected='542f17557ca85f536990690476e4dbef7d6c80cf79899a080fdf909b0fdaf008',
     broad_conditions='30ab2957830db5e7e199137698d91c2f1ef63e625b0e1dc1a865304f23c14ee3',
     assay='483f20daf10499ca4730b64947d4df2d3ba8afe4f73f596230546297b54a6e91',
     observations=MAPPING,independent=identities.CONSENT,episodes=EPISODES,
     table='747daf37c580315c6788dc733d359b70d2bc8c3cbc05446cce363e650f49f019',
     weak='f05b68a8a3eb2a844c89cb8ab6150645bfe0f9777d6bef3ec68fe15aba0e7636')
def chronology(y):
    known=(y>0)&(y<32767)
    a,n=np.unique(y[known],return_counts=True)
    return dict(first=int(a.min())if len(a)else None,last=int(a.max())if len(a)else None,
           counts={str(int(k)):int(i)for k,i in zip(a,n)},undated=int((~known).sum()),
           total=len(y),through_2019=int((known&(y<=2019)).sum()),after_2023=int((known&(y>2023)).sum()))
def years_b(mapping,rows):
    # Independent join from permitted selected activity ID to its document.
    ids=np.loadtxt(check(BROAD12/'selected.tsv.gz',PROVENANCE['broad_selected']),delimiter='\t',skiprows=1,
           dtype='i8',usecols=(0,1))
    doc=np.loadtxt(check(BROAD12/'conditions.tsv.gz',PROVENANCE['broad_conditions']),delimiter='\t',skiprows=1,
           dtype='i8',usecols=(0,14))
    order=np.argsort(ids[:,0])
    terms=mapping['raw'][rows[:,0]].astype('i8')*P+rows[:,2]
    loc=np.searchsorted(ids[order,0],terms)
    eq(ids[order[loc],0],terms)
    keys=ids[order[loc],1]
    ix=np.argsort(doc[:,0]);assert np.all(np.diff(doc[ix,0])>0)
    pos=np.searchsorted(doc[ix,0],keys)
    eq(doc[ix[pos],0],keys)
    return doc[ix[pos],1]
def selected():
    r,rows=collapse('disjoint')
    note=file(EXPAND/'disjoint.json');assert sig(rows)==note['selected']
    c=assemble()
    for k,u in vars(c).items():assert sig(u)==note['fields'][k]
    selected=np.zeros(len(c.source),bool);selected[rows]=True
    return NS(x=c,r=r,rows=rows,selected=selected)
def build():
    receipt=selected()
    x,r,rows,chosen=receipt.x,receipt.r,receipt.rows,receipt.selected
    z=roster();axis=z['eligible']
    assignments=read(check(DOMAIN/'identity.npz',PROVENANCE['independent']),'groups','veto','safe','eligible','early')
    fold=assignments['groups']
    mapped=fold[r.address[rows]]
    assert not assignments['veto'][r.address[rows]].any()
    lookup=np.full(int(fold.max())+1,-1,'i4')
    # The legacy components can group more than one C/P identity. Only
    # assignment to the two independent supplemental streams is needed here.
    supplements=rows[rows>=CP]
    component=fold[r.address[supplements]]
    assert len(component)==len(np.unique(component))
    lookup[component]=supplements
    assert not np.isin(fold[r.address[rows[rows<CP]]],component).any()
    v=read(check(MOL15/'mapping.npz',PROVENANCE['assay']),'raw','y')
    wc=read(check(MOL15/'w_input/observations.npz',PROVENANCE['observations']),'raw','y','early')
    tm=read(check(BREADTH/'table.npz',PROVENANCE['table']),'y0','y1','m','key')
    w0=np.column_stack([wc['y'][:,0]+BASE,wc['y'][:,1],np.where(wc['y'][:,2]==0,32,64)]).astype('i4')
    b0=v['y']
    def cut(A):
        addresses=A[:,0]
        donor=lookup[fold[addresses]]
        valid=(~assignments['veto'][addresses])&(donor>=0)&np.isin(A[:,2],axis)
        return valid
    src=cut(b0)
    # No conclusive original concentration or inhibition label is present
    # on any complementary component. Every B record is exposure only.
    assert (b0[src,1]==2).all()
    bread=b0[src]
    Btime=years_b(v,bread)
    Bsrc=np.column_stack((bread[:,0],bread[:,2],np.full(len(bread),16,'i4')))
    wsel=(~assignments['veto'][w0[:,0]])&(lookup[fold[w0[:,0]]]>=0)&np.isin(w0[:,1],axis)
    Wsrc=w0[wsel]
    time=wc['raw'][Wsrc[:,0]-BASE]
    Wfirst=tm['y0'][time];Wlast=tm['y1'][time]
    ref=np.vstack([Bsrc,Wsrc])
    addr=lookup[fold[ref[:,0]]]
    assert chosen[addr].all()
    compressed=addr.astype('i8')*S+np.searchsorted(axis,ref[:,1])
    keys,index=np.unique(compressed,return_inverse=True)
    bits=np.zeros(len(keys),'u1')
    np.bitwise_or.at(bits,index.ravel(),ref[:,2].astype('u1'))
    signed=np.where((bits&96)==32,1,np.where((bits&96)==64,-1,0))
    broad=(bits&16)>0
    present=broad|(signed!=0)
    retained=chosen[x.i]&(x.i>=CP)
    expected=x.i[retained].astype('i8')*S+x.t[retained]
    eq(keys[present],expected);eq(signed[present],x.y[retained]);eq(broad[present],x.b[retained])
    assert not (x.numeric[retained]).any()
    roles={}
    for j,name in enumerate(SOURCE_NAMES[1:],1):
        sel=retained&(x.source[x.i]==j)
        original=(x.source[addr]==j)
        assert not assignments['veto'][ref[original,0]].any()
        roles[name]=dict(records=int(sel.sum()),active=int((x.y[sel]>0).sum()),weak=int((x.y[sel]<0).sum()),
          exposure=int(x.b[sel].sum()),ungraded=int((x.y[sel]==0).sum()),raw=int(original.sum()),
          contributors=len(np.unique(ref[original,0])),families=len(np.unique(fold[ref[original,0]])))
    # A raw source row may participate in a sign conflict and be discarded.
    # Below each contributing date is counted once per surviving source row.
    keep=(bits[index.ravel()]&96)!=96
    agreement=keep[len(Bsrc):]
    cp=dated();m=~episodes()['disjoint'][cp.i]
    c=chosen[(np.cumsum(~episodes()['disjoint'])-1)[cp.i[m]]]
    assert len(cp.year[m][c])==int((chosen[x.i]&(x.i<CP)).sum())
    eq(cp.label[m][c],x.y[chosen[x.i]&(x.i<CP)])
    eq(cp.target[m][c],axis[x.t[chosen[x.i]&(x.i<CP)]])
    dates={'B_exposure_document':chronology(Btime),'CP_selected_observation':chronology(cp.year[m][c])}
    for k,subset in [('all',agreement),('active',agreement&(Wsrc[:,2]==32)),('weak',agreement&(Wsrc[:,2]==64))]:
        dates['W_'+k+'_first_compound']=chronology(Wfirst[subset])
        dates['W_'+k+'_last_compound']=chronology(Wlast[subset])
    for k,v in dates.items():print(k,{p:a for p,a in v.items()if p!='counts'})
    print(roles)
    capture=OUT/'retrospective/inspection'
    p=capture/'origins.npz'
    npz(p,donor=np.unique(ref[:,0]).astype('i4'),selected=rows)
    report(p.with_suffix('.json'),dict(program=sha(Path(__file__)),sources=PROVENANCE,retained=sig(expected),
          receipt=sha(EXPAND/'disjoint.json'),records=int(chosen[x.i].sum()),aliases=len(np.unique(mapped)),
          conflicting=int(((bits&96)==96).sum()),dropped=int((~present).sum()),secondary=roles,calendar=dates,
          address=sha(p),veto_on_sources=0,quantitative_outside_cp=0))
if __name__=='__main__':build()
