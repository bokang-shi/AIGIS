"""First-study historical examples for date-ordered receptor nomination.

Build yearly cohorts of new chemical identities. Historical assay evidence
for each is restricted to strictly earlier years. Every first report is
kept as an observed weak or active outcome where C/P gives unambiguous
evidence. The chemistry census and identity filters are retrospective.
No later query outcomes or experimental addresses enter this work.
"""
from tetrad_data22 import *
from condense22 import ORD
START=2012
END=2023
FUTURE=END+1
N=18324
K=10
A=2637
def close(events,filters,anchor):
    x=data(events,PROFILE,('fp','protein','eligible','assay_lig','assay_doc','assay_year','assay_t','assay_y',
           'assay_px','assay_e','assay_source'))
    y=data(filters,FILTER,('temporal_keep','broad_index','identity_group','scaffold_group','scaffold_available'))
    axis=np.flatnonzero(x['eligible']).astype('i2');assert len(axis)==S
    keep=y['temporal_keep']&x['eligible'][x['assay_t']]
    assert keep.sum()==835271
    label,ligand,doc,year,target,px,source,endpoint=[x['assay_'+k][keep]for k in
         ('y','lig','doc','year','t','px','source','e')]
    t=np.searchsorted(axis,target)
    eq=np.testing.assert_array_equal
    eq(axis[t],target)
    bank=np.searchsorted(y['broad_index'],ligand)
    eq(y['broad_index'][bank],ligand)
    ids=y['identity_group'][bank]
    yr=year.astype('i4')
    eq(yr,year)
    assert yr.min()>=1900 and yr.max()==END
    first=np.full(doc.max()+1,10000,dtype='i4');last=np.zeros_like(first)
    np.minimum.at(first,doc,yr);np.maximum.at(last,doc,yr)
    eq(first[last>0],last[last>0])
    # The canonical register discards conflicting signs, pinning one
    # quantitative record per measured identity and target.
    key=ids.astype('i8')*S+t
    order=np.lexsort((ligand,doc,yr,key))
    ptr=np.r_[0,np.flatnonzero(np.diff(key[order]))+1]
    good=np.minimum.reduceat(label[order],ptr)==np.maximum.reduceat(label[order],ptr)
    selected=order[ptr[good]]
    ident,i=np.unique(ids[selected],return_inverse=True);i=i.ravel()
    assert len(ident)==440783 and len(selected)==690905
    rows=np.delete(np.arange(len(ident),dtype='i8'),np.union1d(OMIT,SECOND))
    assert len(rows)==440759 and digest(rows)==VERIFY['rows']
    active=np.zeros(len(ident),bool);active[rows]=True
    take=active[i]
    entry=selected[take]
    i=np.searchsorted(rows,i[take]).astype('i4')
    code=t[entry].astype('i2')
    sign=(2*label[entry].astype('i1')-1).astype('i1')
    assert digest(i)==VERIFY['address']and digest(code)==VERIFY['receptor']and digest(sign)==VERIFY['sign']
    assert len(entry)==690642 and (sign>0).sum()==453638
    assert np.all(np.diff(i.astype('i8')*S+code)>0)
    # Chemical inputs for each new identity come from its first dated
    # publication, with ties resolved by the canonical archive order.
    sort=np.lexsort((ligand[entry],doc[entry],yr[entry],i))
    representative=entry[sort[np.r_[0,np.flatnonzero(np.diff(i[sort]))+1]]]
    n=len(rows);assert len(representative)==n
    eq(ids[representative],ident[rows])
    debut=yr[representative].astype('i2')
    assert np.all(yr[entry]>=debut[i])
    league=bank[representative]
    scaffold=y['scaffold_group'][league]
    mask=y['scaffold_available'][league]
    assert mask.dtype==np.bool_
    receptor=x['protein'][axis].astype('f')
    receptor=((receptor-receptor.mean(0))/receptor.std(0).clip(.001)).clip(-5.,5.).astype('f')
    assert receptor.shape==(S,720)and np.isfinite(receptor).all()
    q=np.delete(np.arange(N,dtype='i4'),15874)
    root=data(anchor,ORD,['q','eligible'])
    eq(q,root['q']);eq(axis,root['eligible'])
    concentration=np.nan_to_num((px[entry]-6.35)/1.35,nan=0.).clip(-3.,3.).astype('f')
    tested=np.isfinite(px[entry])
    assert tested.sum()==536198
    values=dict(i=i,t=code,y=sign,observed=tested,px=concentration,source=source[entry],document=doc[entry],
          year=yr[entry].astype('i2'),endpoint=endpoint[entry],debut=debut,
          representative=ligand[representative],group=scaffold,available=mask)
    pin=dict(inputs=VERIFY,derived={k:digest(v)for k,v in values.items()},identity=SUBSET,guard=CUSTODY,
            ligand=LIGAND,assays=PROFILE,filters=FILTER,anchor=ORD,molecules=n,events=len(entry),queries=digest(q),
            eligible=digest(axis),protein=digest(receptor),fingerprint=digest(x['fp'][q]),first=START,last=END)
    return NS(**values,n=n,protein=receptor,axis=axis,q=q,query=x['fp'][q],pin=pin)
def frame(d,year):
    donors=np.flatnonzero(d.debut<year).astype('i4')
    if year==FUTURE:
        index=d.n+np.arange(len(d.q),dtype='i4')
        label=np.zeros(len(d.i),bool)
    else:
        index=np.flatnonzero(d.debut==year).astype('i4')
        label=(d.year==year)&(d.debut[d.i]==year)
        np.testing.assert_array_equal(index,np.unique(d.i[label]))
    fit=d.year<year
    assert np.all(d.debut[d.i[fit]]<year)
    assert not np.intersect1d(index,donors).size
    assert not np.intersect1d(d.document[fit],d.document[label]).size
    assert len(donors)>30000 and len(index)>0
    return NS(year=year,donors=donors,index=index,history=np.flatnonzero(fit),
          observed=np.flatnonzero(label),control=dict(year=year,donor_count=len(donors),donor_digest=digest(donors),
          receivers=len(index),query_digest=digest(index),records=int(fit.sum()),
          learning=int(label.sum()),history=digest(np.flatnonzero(fit)),labels=digest(np.flatnonzero(label))))
def registered():
    source=Path(os.environ['XVIII'])/'inputs/fixed'
    prior=Path(os.environ['XX'])/'results/admission/changes_A/ranked/orders.npz'
    fp=Path(os.environ['WORK'])/'phase17/input/measured.npy'
    d=close(source/'direction18.npz',source/'series_wide.npz',prior)
    assert sha(fp)==LIGAND
    d.fp=np.concatenate([np.load(fp,mmap_mode='r')[d.representative],d.query])
    assert d.fp.shape==(d.n+len(d.q),5,256)
    return d
def folder(label):
    return (Path(os.environ['XXII'])/'results/ranking/prospect'/label,Path(os.environ['SCR'])/'ranking/prospect'/label)
