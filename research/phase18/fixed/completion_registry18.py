"""Training episodes for omitted-target prediction in original retrospective AIGIS.

Each synthetic slate is generated from identities with no overlap of primary
study, exact chemical alias or available scaffold with its receiving fold.
Study labels are carried once per unique chemical identity and eligible
target. Removing each receiving fold before lookup is part of the model.
"""
from bench import *
from scipy.sparse import csr_matrix,coo_matrix
from scipy.sparse.csgraph import connected_components
from series_paths18 import compressed,digest
import gc,psutil
SPACE=B/'completion';SPACE.mkdir(exist_ok=True)
EPISODES=SPACE/'episodes.npz';ROSTER=REPORT/'completion_registry.json'
MARK='fixed-original-18324'
WIDE=B/'series/series_wide.npz';EVENTS=B/'direction/direction18.npz'
RAW=G/'development.npz';DEEP=B/'series/deep/transform.npz'
BIOLOGICAL=B/'biology.npz'
PROOFS={WIDE.name:'cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1',
 EVENTS.name:'e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3',
 RAW.name:'4417ff744e955ff87bdcc1278ba3712f1523ce21fb6edd11b6dbf36d0a8bca59',
 DEEP.name:'b51c2c2002d89a27511322733ebda22b4dff305afa104af1c6574f1dcb873519',
 BIOLOGICAL.name:'5bad6af12d4965073929c858e9571dfa5f0401496032dd3c948118ae2d5524cf'}
SEED=61907;T=2117;M=481044;CHANNELS=('seq','esm','family','mf','physical')
MAXTH=min(2,THREADS)
def checkfile(p):
 assert sha(p)==PROOFS[p.name],p
 return p
def reserve(cap=1.2,free=1.95):
 proc=psutil.Process().memory_info()
 used=max(proc.rss,getattr(proc,'peak_wset',0))/2**30
 avail=psutil.virtual_memory().available/2**30
 if used>cap or avail<free:raise MemoryError(f'peak {used:.3f}/{cap} GB host, available {avail:.3f}/{free} GB')
 return round(used,3)
def components(order):
 # Connect tautomers or alternate spellings mapped to the same identity.
 # Scaffold-free structures form single-identity blocks.
 alias=order['identity_group'];scaf=order['scaffold_group']
 n=int(alias.max())+1;ok=order['scaffold_available']
 i=alias[ok];j=scaf[ok]+n
 size=n+int(scaf.max())+1
 relation=coo_matrix((np.ones(len(i),'i1'),(i,j)),shape=(size,size)).tocsr()
 _,groups=connected_components(relation,directed=False)
 return groups[:n]
def events():
 assert not ON_CX3 and os.environ.get('AIGIS_X18_SCOPE','frozen')=='frozen'
 z=read(checkfile(EVENTS),'assay_lig','assay_t','assay_y','assay_year','assay_doc','eligible')
 u=read(checkfile(WIDE),'temporal_keep','broad_index','scaffold_group','scaffold_available','identity_group')
 eligible=np.flatnonzero(z['eligible']).astype('i2')
 np.testing.assert_array_equal(z['eligible'],read(checkfile(RAW),'eligible')['eligible'])
 assert len(eligible)==T
 use=u['temporal_keep']&z['eligible'][z['assay_t']]
 assert use.sum()==835271 and len(u['broad_index'])==M
 lig=np.searchsorted(u['broad_index'],z['assay_lig'][use]).astype('i4')
 np.testing.assert_array_equal(u['broad_index'][lig],z['assay_lig'][use])
 aliases=u['identity_group'][lig]
 target=np.searchsorted(eligible,z['assay_t'][use]).astype('i4')
 signs=z['assay_y'][use];assert np.isin(signs,[0,1]).all()
 year=z['assay_year'][use];doc=z['assay_doc'][use]
 assert np.isfinite(year).all()and year.max()==2023 and year.min()>=1900
 # Preserve first documented sign when repeated concordantly. Conflicts
 # are not classified as weak or active.
 code=aliases.astype('i8')*T+target
 order=np.lexsort((lig,doc,year,code));ptr=np.r_[0,np.flatnonzero(np.diff(code[order]))+1]
 same=(np.minimum.reduceat(signs[order],ptr)==np.maximum.reduceat(signs[order],ptr))
 chosen=order[ptr[same]]
 assert len(np.unique(code[chosen]))==len(chosen)
 lab=2*signs[chosen].astype('i1')-1
 key,local=np.unique(aliases[chosen],return_inverse=True);local=local.ravel().astype('i4')
 route=np.lexsort((lig[chosen],doc[chosen],year[chosen],local));loc=route[np.r_[0,np.flatnonzero(np.diff(local[route]))+1]]
 representative=lig[chosen[loc]]
 np.testing.assert_array_equal(u['identity_group'][representative],key)
 assigned=doc[chosen[loc]]
 group=components(u)[key]
 # Randomly interleave documents across 4 folds so large panels are balanced.
 # Each molecule is a receiver once. Its other paper labels are available
 # only if their paper belongs to the same receiving fold.
 rng=np.random.default_rng(SEED)
 counts=np.bincount(assigned,minlength=int(doc.max())+1)
 folds=np.full(len(counts),-1,'i1')
 mass=np.zeros(4,'i8')
 for p in np.lexsort((rng.random(len(counts)),-counts)):
  k=np.argmin(mass)if counts[p]else rng.integers(4);folds[p]=k;mass[k]+=counts[p]
 fold=folds[assigned];assigned_event=folds[doc[chosen]]
 agree=fold[local]==assigned_event
 n=len(key)
 assert np.bincount(local[agree],minlength=n).min()>0
 donor=np.zeros((4,n),bool);proof={}
 # Raw cross-study membership includes conflicting and redundant rows.
 lookup=np.full(int(u['identity_group'].max())+1,-1,'i4');lookup[key]=np.arange(n)
 row=lookup[aliases];present=row>=0
 for k in range(4):
  q=fold==k
  reject=np.isin(group,np.unique(group[q]))
  crossed=present&(folds[doc]==k)
  reject[row[crossed]]=True
  donor[k]=~reject
  documents=doc[chosen[agree&q[local]]]
  d=donor[k]
  assert not np.any(q&d)
  assert not np.intersect1d(group[d],group[q]).size
  assert not np.intersect1d(doc[present&d[row.clip(0)]],np.unique(documents)).size
  src=d[local];dst=agree&q[local]
  proof[str(k)]=dict(queries=q.sum(),query_labels=dst.sum(),query_active=(lab[dst]>0).sum(),
   donor_ligands=d.sum(),donor_labels=src.sum(),query_studies=np.unique(documents).size,
   donor_coverage=np.unique(target[chosen[src]]).size,scaffold_groups=np.unique(group[q]).size,
   query=digest(q),donors=digest(d),shared_aliases=0,shared_scaffolds=0,shared_query_documents=0)
  assert d.sum()>n//3
 packet=dict(eligible=eligible,representative=representative,alias=key,scaffold=group,
   fold=fold,donor=donor,i=local,t=target[chosen].astype('i2'),y=lab,train=agree)
 info=dict(rows=len(aliases),identities=n,events=len(local),active=int((lab>0).sum()),
            weak=int((lab<0).sum()),conflicts=int((~same).sum()),concordant=len(aliases)-len(ptr),
            training=int(agree.sum()),outside_training=int((~agree).sum()),support=np.unique(target[chosen]).size,
            initial_year=int(year.min()),last_year=int(year.max()),episodes=proof)
 return packet,info
def source():
 assert not ON_CX3 and os.environ.get('AIGIS_X18_SCOPE','frozen')=='frozen'
 note=json.loads(ROSTER.read_text())
 assert note['files'][EPISODES.name]==sha(EPISODES)and note['operation']==sha(Path(__file__))
 assert note['schema']==PROOFS and note['role']==MARK
 u=read(EPISODES)
 for k,v in u.items():assert digest(v)==note['keys'][k]
 for k in range(4):
  q=u['fold']==k;tr=u['donor'][k]
  assert not (q&tr).any()and not np.intersect1d(u['scaffold'][q],u['scaffold'][tr]).size
 return u
def main():
 if ROSTER.exists():source();return
 p,info=events()
 compressed(EPISODES,**p)
 done(ROSTER.stem,[EPISODES],operation=sha(Path(__file__)),schema=PROOFS,registered=info,keys={k:digest(v)for k,v in p.items()},
   seed=SEED,role=MARK,peak=reserve(),development_outcomes=0,
   notes='Documents, R2 aliases and available scaffold groups removed from donor episodes. Full historical bank is used for the later development cohort. This is a pre-proteome retrospective fit.')
 source()
 for k,v in info['episodes'].items():log(k,v['queries'],v['donor_ligands'],v['donor_coverage'])
 log('registration',info['events'],info['training'],info['identities'],reserve())
if __name__=='__main__':main()
