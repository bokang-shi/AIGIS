"""Register held recipients and exclude their historical aliases and publications.

This stage reads no activity sign, contemporary assay result or teacher order.
The assays contribute only ligand, protein and publication identifiers to the
exclusion. The historical map of accepted structure addresses was signed first.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import os,sys
import admit20 as c
import motif_complete20 as mo

FILES=mo.FILES+('family_scope20.py','FAMILY_HOLDOUT.md')
ROOT=c.STORE/'family_A'
CACHE=c.CACHE/'family_A'
WEIGHTS=c.MODEL/'family_A'
N=20429
K=6
ORDER=tuple((scheme,fold)for scheme in ('family','protein')for fold in range(K))
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
MOLECULE='83f8fe96e0f7394604711f60627ef69647969810ed77dbe3b0d9e84077ad2134'
PINS={
 'registry/full/axis.npz':'e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad',
 'registry/full/pfam.npz':'b3c025754305ccf6571207cdbce80da0acf2eeebd5cb2b7142f5e146606e47bd',
 'registry/full/pfam_meta.npz':'c5e7947075c27ec5b8cfcff4b952ed879d2445f4af6f535ae871bd944ab4b193',
 'chemistry/nov2023/annotation23.npz':'87989ad370a8c5d6c370eb4f566a743f800cf0d872fa25c80a73d870cd085a74',
 'fixed/direction18.npz':'e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3',
 'fixed/series_wide.npz':mo.source.WIDE}
def file(name):
    path,=tuple(k for k in PINS if k.endswith('/'+name))
    return c.pin(Path(os.environ['XVIII'])/'inputs'/path,PINS[path])
def axis():
    x=NS(**c.read(file('axis.npz'),'axis_sha256','seq_group','length','legacy_to_row',
                 'legacy_ok','legacy_reviewed','acc','global_id','seq_sha256','legacy_acc',
                 'legacy_global_id','legacy_seq_sha256'))
    assert str(x.axis_sha256)==AXIS and len(x.acc)==N
    t=np.flatnonzero(x.legacy_ok).astype('i2')
    row=x.legacy_to_row[t]
    valid=row>=0;registered=row[valid]
    assert len(t)==c.S and len(registered)==len(np.unique(registered))==2111
    c.eq(valid,x.legacy_reviewed[t])
    for name in ('acc','global_id','seq_sha256'):
        c.eq(getattr(x,'legacy_'+name)[t[valid]],getattr(x,name)[registered])
    return x,t,row
def normalized(g):
    return np.unique(g,return_inverse=True)[1].ravel().astype('i4')
def domains():
    z=NS(**c.read(file('annotation23.npz'),'axis_sha256','row','col','group_names','groups','tags'))
    new=sparse.load_npz(file('pfam.npz')).tocsr().astype('f4')
    meta=NS(**c.read(file('pfam_meta.npz'),'axis_sha256','names'))
    assert str(z.axis_sha256)==str(meta.axis_sha256)==AXIS
    loc=np.flatnonzero(z.group_names[z.groups]=='Pfam')
    oldnames=np.asarray([x.split(':')[1]for x in z.tags[loc]])
    old=sparse.csr_matrix((np.ones(len(z.row),'f4'),(z.row,z.col)),shape=(N,len(z.tags)))[:,loc]
    all_names=np.union1d(meta.names,oldnames)
    assert len(all_names)==10053 and new.shape==(N,len(meta.names))
    def project(x,names):
        r=x.tocoo()
        return sparse.csr_matrix((np.ones(len(r.row),'i4'),(r.row,np.searchsorted(all_names,names)[r.col])),
                    shape=(N,len(all_names)))
    combined=project(old,oldnames).maximum(project(new,meta.names))
    combined.data[:]=1
    return combined
def partition(family,protein,scored):
    possible=np.flatnonzero(scored)
    fg=family[possible];pg=protein[possible]
    weights=np.bincount(fg)
    used=np.zeros(K,'i4');assign=np.full(len(weights),-1,'i4')
    for j in np.argsort(-weights,kind='stable'):
        if weights[j]:
            fold=np.argmin(used)
            assign[j]=fold;used[fold]+=weights[j]
    fam=np.full(c.S,-1,'i2');fam[possible]=assign[fg]
    pg=normalized(pg)
    rng=np.random.default_rng(741956)
    current=np.zeros(K,'i4')
    seq=np.full_like(fam,-1)
    for j in rng.permutation(pg.max()+1):
        idx=possible[pg==j]
        f=np.argmin(current/used)
        seq[idx]=f;current[f]+=len(idx)
    if np.max(abs(current-used))>8:raise ValueError(('unequal folds',current,used))
    return fam,seq
def strata():
    x,t,row=axis()
    valid=row>=0
    loc=np.flatnonzero(valid)
    rr=row[valid]
    dom=domains()[rr]
    identity=normalized(x.seq_group[rr])
    same=sparse.csr_matrix((np.ones(len(rr),'i4'),(np.arange(len(rr)),identity)),shape=(len(rr),int(max(identity))+1))
    mapping=sparse.hstack((dom,same),format='csr')
    full=sparse.bmat([[None,mapping],[mapping.T,None]],format='csr')
    _,labels=connected_components(full,directed=False)
    family=np.full(c.S,-1,'i4');family[loc]=normalized(labels[:len(rr)])
    protein=np.full(c.S,-1,'i4');protein[loc]=identity
    width=np.zeros(c.S,'i4');width[loc]=np.diff(dom.indptr)
    size=np.zeros(c.S,'i4');size[loc]=x.length[rr]
    scoped=width>0
    fam,seq=partition(family,protein,scoped)
    for fold in range(K):
        for group,clusters in ((seq,protein),(fam,family)):
            held=group==fold;remaining=scoped&~held
            assert not np.intersect1d(clusters[held],clusters[remaining]).size
            assert not np.intersect1d(x.seq_sha256[row[held]],x.seq_sha256[row[remaining]]).size
        withheld=np.unique(dom[fam[loc]==fold].indices)
        donor=np.unique(dom[(fam[loc]>=0)&(fam[loc]!=fold)].indices)
        assert not np.intersect1d(withheld,donor).size
    return dict(target=t,row=row,exact=valid,scored=scoped,length=size,width=width,
           sequence=protein,component=family,protein=seq,family=fam)
def context(axis):
    h=c.note(mo.ROOT/'source.json',MOLECULE)
    if h['source']!=c.code(mo.FILES)or h['assessment']:raise ValueError('unapproved historical bank')
    b=NS(**c.read(c.pin(mo.ROOT/'source.npz',h['labels']),'row','target','alias','q','eligible','fold'))
    x=NS(**c.read(c.pin(c.OLDIN/'profiles/late_inputs.npz',c.PROFILES),
                 'address','ptr','target','eligible','q','fold'))
    c.eq(x.q,b.q);c.eq(x.fold,b.fold);c.eq(x.eligible,axis['target']);c.eq(b.eligible,x.eligible)
    assert len(x.q)==c.SIZE and 15874 not in x.q
    groups=c.read(c.pin(c.OLDIN/'profiles/density_guard.npz',mo.source.GUARD),'late_aliases')['late_aliases']
    assert len(groups)==len(x.address)and len(np.unique(groups))==941611
    profile=np.repeat(groups,np.diff(x.ptr))
    assert len(profile)==len(x.target) and x.target.min()>=0 and x.target.max()<c.S
    d=NS(**c.read(file('direction18.npz'),'assay_lig','assay_t','assay_doc','eligible'))
    c.eq(np.flatnonzero(d.eligible),axis['target'])
    index=c.read(file('series_wide.npz'),'broad_index')['broad_index']
    c.eq(index,np.unique(d.assay_lig))
    into=np.full(c.T,-1,'i4');into[axis['target']]=np.arange(c.S)
    code=into[d.assay_t]
    alias=np.full(max(int(x.address.max()),int(index.max()))+1,-1,'i8')
    assert groups.min()>=0 and len(np.unique(x.address))==len(x.address)
    alias[x.address]=groups
    names=alias[d.assay_lig]
    assert np.isin(b.alias,groups).all() and np.all(d.assay_doc>=0)
    return NS(primary=b,all_alias=profile,all_target=x.target,paper=d.assay_doc,groups=names,code=code)
def omission(h,d,regime,fold):
    chosen=h[regime]
    receiver=chosen==fold
    eligible=h['scored']&~receiver
    assert not np.any(receiver&eligible)
    direct=(d.code>=0)&~eligible[d.code.clip(0)]
    historical=np.unique(d.all_alias[~eligible[d.all_target]])
    assert historical.min()>=0
    # Documents linked to any disallowed eligible receptor, plus documents in
    # which a vetoed historical identity was mentioned. Do not allow a blocked
    # structure back in on a different target or at another assay endpoint.
    stop=direct|np.isin(d.groups,historical)
    papers=np.unique(d.paper[stop])
    veto=np.isin(d.paper,papers)
    identities=np.union1d(historical,d.groups[veto&(d.groups>=0)])
    b=d.primary
    prior=~np.isin(b.alias,historical)
    keep=~np.isin(b.alias,identities)
    use=keep[b.row]
    assert np.all(eligible[b.target[use]])and np.all(keep<=prior)
    srch=np.isin(d.groups,b.alias[keep])
    assert not np.any(srch&direct)and not np.intersect1d(d.paper[srch],papers).size
    assert not np.intersect1d(d.all_alias[~eligible[d.all_target]],b.alias[keep]).size
    assigned=np.bincount(b.target[use],minlength=c.S)
    assert not np.any(assigned[receiver])
    graph=h['component']
    stats=dict(regime=regime,fold=fold,receivers=int(receiver.sum()),
      families=len(np.unique(graph[receiver])),after_alias=int(prior.sum()),retained=int(keep.sum()),
      historical_records=int(use.sum()),donors=int(np.count_nonzero(assigned)),
      shared_components=int(np.sum(np.isin(graph[receiver],graph[assigned>0]))),
      excluded_papers=len(papers),retained_papers=len(np.unique(d.paper[srch])),
      forbidden_identity=0,forbidden_paper=0,digest=c.sig(keep))
    if regime=='family' and stats['shared_components']:raise RuntimeError('shared component')
    return keep,stats
def label(scheme,k):return scheme+str(k)
def launch():
    scope=strata()
    c.log('COLD STRATA',np.count_nonzero(scope['exact']),np.count_nonzero(scope['scored']),
      np.bincount(scope['family']+1).tolist(),np.bincount(scope['protein']+1).tolist())
    data=context(scope)
    scope.update(q=data.primary.q,fold=data.primary.fold)
    checks={}
    for regime,k in ORDER:
        tag=label(regime,k)
        scope['keep_'+tag],checks[tag]=omission(scope,data,regime,k)
        z=checks[tag]
        c.log('UNLINKED',tag,*[z[k]for k in ('receivers','families','after_alias','retained','donors','shared_components')])
    table=c.store(ROOT/'eligibility.npz',scope)
    key=c.save(ROOT/'eligibility.json',dict(source=c.code(FILES),source_bank=MOLECULE,aliases=mo.source.GUARD,
           files=PINS,record=table,signs=False,assessment=False,checks=checks,fields={k:c.sig(v)for k,v in scope.items()}))
    c.log('COLD ELIGIBILITY',key,table)
if __name__=='__main__':
    with c.threadpool_limits(limits=1,user_api='blas'):launch()
