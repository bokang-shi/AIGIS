"""Fully isolated original-benchmark temporal training episodes.

Slots 1-4 are rolling-origin forecasts restricted by publication and chemistry
identity. Slot 6 transfers to the original later development benchmark with
the incumbent's historical C/P23 roster including its undated measurements.
No later labels enter the episode features. Slot 5 is intentionally forbidden.
"""
from series_extension18 import *
WIDE=(RUN/'inputs/fixed'if ON_CX3 else SERIES)/'series_wide.npz'
FULL_PINS={'series_wide.npz':'cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1',**OLD_PINS,
 'scope18.npz':PINS['scope18.npz'],'series18.npz':PINS['series18.npz'],'fingerprints':PINS['fingerprints']}
M=481044;ALLW=M+N
F_MODEL=PERSIST/'original/index';F_OUT=SERIES/'original';F_TEMP=TEMP/'original'
F_COUNTS={1:(124809,95137),2:(220253,90120),3:(310725,91150),4:(402456,74190),6:(M,N)}
def verify_full():
 for f in (WIDE,ORIGINAL,DIRECTION,CUTS,SOURCE):assert sha(f)==FULL_PINS[f.name],f
 assert sha(FP)==FULL_PINS['fingerprints']
def roster_full(slot):
 assert slot in F_COUNTS
 z=read(WIDE,'temporal_keep','identity_group','broad_index')
 a=read(DIRECTION,'assay_lig','assay_year','assay_doc')
 year=a['assay_year']
 # Signed pretraining labels are deliberately loaded after this registration.
 original=z['broad_index'];cp=np.searchsorted(original,a['assay_lig']).astype('i4')
 assert np.array_equal(original[cp],a['assay_lig'])
 if slot<5:
  start,last=BANDS[slot-1]
  mask=z['temporal_keep'];tr=mask&(year<start)
  donors=np.unique(cp[tr]).astype('i4')
  identities=z['identity_group']
  allow=mask&(year>=start)&(year<=last)&~np.isin(identities[cp],identities[donors])
  check=np.flatnonzero(allow).astype('i4')
  query=np.unique(cp[allow]).astype('i4')
  assert not np.intersect1d(identities[query],identities[donors]).size
  assert not np.intersect1d(a['assay_doc'][allow],a['assay_doc'][tr]).size
  assert np.all(year[tr]<start)and np.all(year[allow]>=start)
 else:
  start,last=2024,2025
  tr=np.ones(len(cp),bool);donors=np.arange(M,dtype='i4')
  check=np.array([],dtype='i4')
  query=M+np.arange(N,dtype='i4')
  assert len(cp)==850278
 assert (len(donors),len(query))==F_COUNTS[slot]
 train=np.flatnonzero(tr).astype('i4')
 assert not np.intersect1d(train,check).size and not np.intersect1d(donors,query).size
 meta=dict(slot=slot,start=start,last=last,train_rows=len(train),donor_ligands=len(donors),
   test_ligands=len(query),historical_evaluation_rows=len(check),training=digest(train),
   donor_rows=digest(donors),scoring_rows=digest(query),evaluation=digest(check),spec='original_cp',
   undated=int((~np.isfinite(year[train])).sum()),dates_enforced=slot<5)
 return dict(train=train,donors=donors,query=query,eval=check,meta=meta,broad_index=original,wide=True)
def training_full(split):
 rows=split['train'];donors=split['donors']
 names=('doc','lig','t','e','year','cell','px','y')
 with np.load(DIRECTION,allow_pickle=False)as z:
  d={k:z['assay_'+k][rows]for k in names}
  d['eligible']=z['eligible']
 assert np.array_equal(d['eligible'],read(SOURCE,'eligible')['eligible'])
 cp=np.searchsorted(split['broad_index'],d.pop('lig'));lig=np.searchsorted(donors,cp)
 assert np.array_equal(donors[lig],cp)and np.array_equal(np.unique(lig),np.arange(len(donors)))
 d['lig']=lig.astype('i4')
 d['assay_group']=d.pop('cell')
 e=d.pop('e')
 d['ep']=np.where(e==1,2,1).astype('i4')
 # Historical context is coarser than the separately registered assay IDs.
 # This pairing is at paper and endpoint-class level, never an assay claim.
 code=(d['doc'].astype('i8')*M+cp)*2+e
 d['matched_panel']=np.unique(code,return_inverse=True)[1].ravel().astype('i4')
 d['value']=d.pop('px')
 quantitative=np.isfinite(d['value']);d['exact']=quantitative
 # Missing quantitative values have an observed sign only. No numeric
 # potency or censoring direction is inferred for those observations.
 d['limit']=np.zeros(len(rows),'i1')
 d['eligible_donor']=donors
 assert np.array_equal(d['value'][quantitative]>=6.,d['y'][quantitative]==1)
 if split['meta']['slot']<5:
  assert np.all(d['year']<split['meta']['start'])and np.all(d['year']>=1900)
 return d
def full_terms(name,split):
 assert split['meta']['slot']in F_COUNTS
 z=read(F_MODEL/(name+'.npz'),'offset','indices','values','sizes','num_terms')
 a=csr_matrix((z['values'],z['indices'],z['offset']),shape=(ALLW,int(z['num_terms'])))
 a.sort_indices();assert a.has_canonical_format
 q=a[split['query']];d=a[split['donors']]
 size=z['sizes'][split['query']]
 del a,z;gc.collect()
 df=np.bincount(d.indices,minlength=d.shape[1])
 cutoff=len(split['donors'])if name=='core'else min(12000,int(len(split['donors'])*.10))
 keys=np.flatnonzero((df>0)&(df<=cutoff));assert len(keys)>0
 d=d[:,keys];q=q[:,keys];d.sort_indices();q.sort_indices()
 assert d.has_canonical_format and q.has_canonical_format
 assert np.array_equal(np.bincount(d.indices,minlength=len(keys)),df[keys])
 meta=dict(vocabulary=len(keys),df_cap=cutoff,donor_entries=d.nnz,query_entries=q.nnz,
  queries_with_support=np.count_nonzero(np.diff(q.indptr)),columns=digest(keys.astype('i4')))
 return d,q,df[keys],size,meta
def full_index_card():
 path=REPORT/'series_wide_index.json';card=json.loads(path.read_text())
 assert card['inputs']==FULL_PINS and card['declaration']==sha(HERE/'series_full18.py')
 assert all(sha(F_MODEL/k)==v for k,v in card['files'].items())
 return sha(path)
