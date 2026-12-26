"""Construct chemistry-only search tasks from pre-approved, signed rosters."""
from broad_cases18 import *
from joint_broad_identity18 import code,groups,canonical
from joint_broad_worker18 import validate,MODES
from types import SimpleNamespace
DEST=T/'broad_joint'
SEED=2718113
def panel(name):
 path,g,files=resolution(name);reg=g['assets']['challenge']
 approved=reg['paths'];rel='registry/geometry/contact23/application_'+name+'.npz'
 assert sha(ROOT/rel)==approved[rel]and sha(T/'publication_guard18.npz')==GUARD
 m=read(ROOT/rel,'any_alias','panel_sha256')
 p=T/(name+'.npz')
 assert sha(p)==str(m['panel_sha256'])
 origin=read(path/'orders.npz','origin')['origin']
 np.testing.assert_array_equal(np.flatnonzero(~m['any_alias']),origin)
 perm='conservative_'+name+'_query_keep'
 assert read(T/'publication_guard18.npz',perm)[perm][origin].all()
 retain=np.ones(len(origin),bool)
 if name=='offaxis':
  k='evaluation/offaxis_identity.npz'
  assert sha(ROOT/k)==approved[k]
  q=read(ROOT/k,'identity_query_keep','panel_sha256')
  assert str(q['panel_sha256'])==str(m['panel_sha256'])
  retain=q['identity_query_keep'][origin]
 raw=read(p,'five','conn','neutral','scaffold','year','q_year_max','q','report_pair','report_doc','report_year','doc_id')
 ix=origin[retain];shape=len(ix)
 assert shape=={'offaxis':2651,'supported_late':45100}[name]
 lookup=np.full(len(raw['year']),-1,'i4');lookup[ix]=np.arange(shape)
 query=lookup[raw['q'][raw['report_pair']]]
 use=query>=0
 source=raw['doc_id'][raw['report_doc'][use]]
 time=raw['report_year'][use]
 query=query[use]
 first=np.full(shape,2100,'i4');np.minimum.at(first,query,time)
 np.testing.assert_array_equal(first,raw['year'][ix])
 assert np.isin(first,[2024,2025]).all()and np.isin(time,[2024,2025]).all()
 return SimpleNamespace(five=raw['five'][ix],raw=raw['conn'][ix],neutral=raw['neutral'][ix],
    scaffold=raw['scaffold'][ix],year=first,origin=ix,location=np.flatnonzero(retain),queries=query,
    documents=source,time=time,approval=sha(path/'screen.json'),tag=name)
def both():
 a,b=(panel(k)for k in PANELS);n=len(a.year)
 out={k:np.concatenate((getattr(a,k),getattr(b,k)))for k in
     ('five','raw','neutral','scaffold','year','origin','location','documents','time')}
 return SimpleNamespace(**out,query=np.r_[a.queries,b.queries+n],source=np.r_[np.zeros(n,'i4'),np.ones(len(b.year),'i4')],
      approval={a.tag:a.approval,b.tag:b.approval})
def create():
 d=both();p=d.five
 raw,neutral,scaffold=d.raw,d.neutral,d.scaffold
 n=len(p);rows=np.arange(n,dtype='i4')
 fp=np.ascontiguousarray(p[:,0])
 donor,cluster,rank=canonical(p,raw,neutral)
 # Earlier peers are independently deduplicated from only those molecules
 # already reported in 2024, even if a molecule has another record in 2025.
 prior=np.flatnonzero(d.year==2024)
 known,_,_=canonical(p[prior],raw[prior],neutral[prior]);historical=prior[known]
 early=np.r_[raw[prior],neutral[prior]]
 signed=fp.view('V256').reshape(-1)
 novel=(d.year==2025)&~np.isin(raw,early)&~np.isin(neutral,early)&~np.isin(signed,signed[prior])
 earlier_docs=np.unique(d.documents[d.time==2024])
 absent=np.ones(n,bool);absent[d.query[np.isin(d.documents,earlier_docs)]]=False
 new_scaffold=(scaffold!='')&~np.isin(scaffold,scaffold[prior])
 strict=novel&absent&new_scaffold
 # The disjoint control also removes transitive links through reporting
 # documents, non-empty scaffolds and alternate chemical identities.
 good=scaffold!=''
 connected=groups(n,((rows,cluster),(rows[good],scaffold[good]),(d.query,d.documents)))
 flags=np.zeros(n,'i4');flags[donor]|=1;flags[historical]|=2
 index=rank[flags[rank]>0]
 np.testing.assert_array_equal(index[(flags[index]&2)>0],historical)
 assert not np.intersect1d(cluster[d.source==0],cluster[d.source==1]).size
 rng=np.random.default_rng(SEED)
 random_rank=rng.permutation(len(donor))[cluster]
 library=code(scaffold[donor])
 order=np.lexsort((rng.permutation(len(donor)),rng.permutation(library.max()+1)[library]))
 matched=np.empty(len(order),'i4');matched[order]=np.arange(len(order))//96
 info=np.column_stack((cluster,d.source,connected,random_rank//8,random_rank//96,random_rank//960,
      matched[cluster],novel)).astype('i4')
 transfer=dict(bits=fp,info=info,index=index.astype('i4'),eligible=flags[index])
 validate(transfer)
 files=dict(origin=d.origin,location=d.location,first=d.year,sources=d.source,strict=strict,novel=novel,
    new_scaffold=new_scaffold,unseen_source=absent,cluster=cluster,direct_reps=donor,prior_reps=historical)
 DEST.mkdir(exist_ok=True,parents=True)
 for name,contents in [('chemistry.npz',transfer),('registration.npz',files)]:
  path=DEST/name
  if not path.exists():save(path,**contents)
  else:
   for k,v in read(path,*contents).items():np.testing.assert_array_equal(v,contents[k])
 totals={}
 for j,k in enumerate(PANELS):
  ix=d.source==j
  totals[k]=dict(rows=int(ix.sum()),prior=int((ix&(d.year==2024)).sum()),current=int((ix&(d.year==2025)).sum()),
     unique=int(ix[donor].sum()),historical=int(ix[historical].sum()),new=int((ix&novel).sum()),strict=int((ix&strict).sum()),
     connected=len(np.unique(connected[ix])))
 card=dict(seed=SEED,authority=d.approval,axis=AXIS,guard=GUARD,methods=list(MODES),totals=totals,
    files={k:sha(DEST/k)for k in ('chemistry.npz','registration.npz')},
    scripts={k:sha(H/k)for k in ('joint_broad_identity18.py','joint_broad_input18.py','joint_broad_worker18.py','joint_broad_peers.cpp')})
 output=DEST/'input.json'
 if output.exists():assert load(output)==card
 else:dump(output,card)
 print(totals,card['files'],(DEST/'chemistry.npz').stat().st_size,sha(output))
if __name__=='__main__':create()
