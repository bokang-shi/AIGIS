"""Historical pseudo-query registration with commitment to chemistry and article exclusions."""
import sys,os
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
import matched20 as audit
from matched20 import c,cv
ROOT=c.STORE/'reliability_A'
FILES=audit.SRC+('reliability20.py','RELIABILITY.md')
WIDE='cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1'
def crosstab(u,v,shape):
    # Copy all index vectors before sparse mutating operations.
    m=sp.csr_matrix((np.ones(len(u),bool),(u,v)),shape=shape,copy=True)
    m.sort_indices()
    return m
def groups(keys,total):
    rows=[];cols=[]
    for index,value in keys:
        order=np.argsort(value,kind='stable')
        a=value[order];tie=(a[1:]==a[:-1])
        rows.append(index[order[:-1][tie]]);cols.append(index[order[1:][tie]])
    m=crosstab(np.concatenate(rows),np.concatenate(cols),(total,total))
    return cg.connected_components(m,directed=False,return_labels=True)[1].astype('i4')
def fingerprint(a,b):
    # Never bin by a mere count; use the whole 2,048-bit channel.
    bound=np.empty(len(b),'V256')
    nonempty=np.empty(len(b),bool)
    for j in range(0,len(b),8192):
        sl=slice(j,j+8192)
        y=np.ascontiguousarray(a[b[sl]])
        nonempty[sl]=y.any(1)
        bound[sl]=y.view('V256').ravel()
    return np.flatnonzero(nonempty).astype('i4'),bound[nonempty]
def boundaries(x):
    a=(Path(os.environ['XVIII'])/'inputs/fixed'if c.REMOTE else c.OLDIN/'series')
    b=a if c.REMOTE else c.OLDIN/'direction'
    u=c.read(c.pin(a/'series_wide.npz',WIDE),'broad_index','identity_group','scaffold_group',
                  'scaffold_available','temporal_keep')
    v=c.read(c.pin(b/'direction18.npz',audit.EVENTS),'assay_lig','assay_doc','assay_year')
    ids=u['broad_index'];events=v['assay_lig'];doc=v['assay_doc']
    assert len(ids)==len(np.unique(ids))==481044 and np.min(ids)>=0 and np.max(ids)<cv.CP
    assert len(events)==len(doc)==850278 and len(u['temporal_keep'])==len(events)
    assert np.array_equal(np.sort(ids),np.unique(events))
    assert np.all(np.isfinite(v['assay_year'][u['temporal_keep']]))
    assert np.max(v['assay_year'][u['temporal_keep']])<=2023
    # Restrict the chemistry read and direct article aliases to the allowed historical roster.
    use=np.isin(ids,x['address'])
    allowed=ids[use];size=len(allowed);idx=np.arange(size,dtype='i4')
    loc=np.full(cv.CP,-1,'i4');loc[allowed]=idx
    records=loc[events]>=0
    cur=loc[events[records]]
    docs=doc[records].astype('i4')
    keys=[(idx,u['identity_group'][use])]
    z=audit.prints()
    base=groups(keys,size)
    alias_counts=[]
    for k in range(5):
        keys2=fingerprint(z[:,k],allowed)
        base=groups([(idx,base),keys2],size)
        alias_counts.append(int(base.max()+1))
    available=u['scaffold_available'][use]
    scaffold=groups([(idx,base),(idx[available],u['scaffold_group'][use][available])],size)
    article=groups([(idx,scaffold),(cur,docs)],size)
    m=crosstab(scaffold[cur],docs,(scaffold.max()+1,docs.max()+1))
    assert m.getnnz(axis=1).min()>0
    return dict(ids=allowed,inv=loc,alias=base,component=scaffold,block=article,lookup=m,
        history=u['temporal_keep'],year=v['assay_year'],trace=alias_counts,docs=len(np.unique(docs)))
def register():
    x=audit.inputs();z=boundaries(x);a,report=audit.history(x)
    # matched20 signs kept np.flatnonzero addresses as native index integers, then stores them as int32.
    assert a['event'].dtype==np.int32 and a['event'].min()>=0 and a['event'].max()<len(z['history'])
    assert c.sig(a['event'].astype(np.intp))==report['rows']=='99f059e20c875390d47511257e4cd341721191737f003380689a50ac7b08dd81'
    chosen=z['history'][a['event']]
    yrs=z['year'][a['event'][chosen]]
    assert np.isfinite(yrs).all() and yrs.max()<=2023
    i,t,y,doc=[a[k][chosen]for k in ('i','t','y','doc')]
    ligand,ix=np.unique(i,return_inverse=True);ix=ix.ravel()
    bank=z['inv'][ligand]
    assert bank.min()>=0
    chemistry=z['component'][bank]
    alias=z['alias'][bank]
    block=z['block'][bank]
    article=z['lookup']
    assert np.asarray(article[chemistry[ix],doc]).ravel().sum()==len(doc)
    assert len(np.unique(doc))>5000 and not len(np.setdiff1d(ligand,z['ids']))
    key=ix.astype('i8')*c.S+t
    uniq,idx,back=np.unique(key,return_index=True,return_inverse=True)
    c.eq(y,y[idx][back.ravel()])
    count=np.bincount(uniq//c.S,minlength=len(ligand))
    assert count.min()>=1
    registry=dict(ligand=ligand.astype('i4'),target=(uniq%c.S).astype('i2'),y=y[idx].astype('i1'),
        ptr=np.r_[0,count.cumsum()].astype('i4'),depth=count.astype('i4'),alias=alias,component=chemistry,
        block=block,docs=article.indices.astype('i4'),doc_ptr=article.indptr.astype('i4'),
        eligible=x['eligible'],event=a['event'][chosen])
    assert np.isin(registry['y'],[-1,1]).all()
    assert not audit.clashes(x['fp'],audit.prints(),ligand).any()
    # The excluded paper sets may cross other papers via scaffold aliases.
    # Quantify the stricter fully transitive interpretation before selecting the design.
    sizes=np.bincount(block);sizes=sizes[sizes>0]
    indices=(.50,.90,.95,.99,1.)
    summary=dict(input_addresses=len(z['ids']),alias_stages=z['trace'],docs=z['docs'],
       signed_docs=len(np.unique(doc)),dates=[yrs.min(),yrs.max()],articles=len(sizes),molecules=len(ligand),
       receptors=len(np.unique(t)),roles=len(uniq),active=np.sum(y[idx]>0),weak=np.sum(y[idx]<0),
       recorded=chosen.sum(),aliases=len(np.unique(alias)),scaffolds=len(np.unique(chemistry)),
       size=np.quantile(sizes,indices).tolist(),largest_share=float(sizes.max()/len(ligand)),
       cover=sizes[sizes<=1000].sum(),article_depth=np.quantile(np.diff(article.indptr)[chemistry],indices).tolist())
    h=c.store(ROOT/'registry.npz',registry)
    tag=c.save(ROOT/'registry.json',dict(files=c.code(FILES),history=report,matrix=c.PROFILES,wide=WIDE,
       earlier=audit.EVENTS,source=cv.SIGNED[0],fields={k:c.sig(v)for k,v in registry.items()},
       labels_opened=False,roles=h,summary=summary))
    c.log('HISTORY SIZE',summary)
    c.log('HISTORY REGISTERED',tag,h)
if __name__=='__main__':register()
