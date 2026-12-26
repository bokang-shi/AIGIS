"""Molecule and study chronology for the registered transfer experiment."""
from series_paths18 import *
from scipy.sparse import csr_matrix
BANDS=((2015,2017),(2018,2019),(2020,2021),(2022,2023),(2024,2025))
EXPECTED=((50072,46435),(96620,45239),(142023,51923),(194145,42776),(237348,45119))
TOP={'binary':128,'stereo':72,'features':72,'core':48}
def roster(slot):
 assert 1<=slot<=5
 start,last=BANDS[slot-1]
 z=read(SOURCE,'year','doc','lig','identity_group','broad_index')
 year=z['year'];compound=z['lig'];blocks=z['identity_group']
 assert np.unique(z['doc']).size==np.unique(z['doc'].astype('i8')*10000+year).size
 tr=year<start
 donors=np.unique(compound[tr]).astype('i4')
 if slot<5:
  first=(year>=start)&(year<=last)
  new=~np.isin(blocks[compound],blocks[donors])
  consider=first&new
  queries=np.unique(compound[consider]).astype('i4')
  check=np.flatnonzero(consider).astype('i4')
  assert not np.intersect1d(blocks[donors],blocks[queries]).size
  assert not np.intersect1d(z['doc'][tr],z['doc'][consider]).size
 else:
  queries=np.arange(HISTORICAL,UNION,dtype='i4')
  check=np.array([],dtype='i4')
 assert (len(donors),len(queries))==EXPECTED[slot-1]
 train=np.flatnonzero(tr).astype('i4')
 assert np.all(year[train]<start)and not np.intersect1d(train,check).size
 assert not np.intersect1d(donors,queries).size
 meta=dict(slot=slot,start=start,last=last,train_rows=len(train),donor_ligands=len(donors),
   test_ligands=len(queries),historical_evaluation_rows=len(check),training=digest(train),
   donor_rows=digest(donors),scoring_rows=digest(queries),evaluation=digest(check))
 return dict(train=train,donors=donors,query=queries,eval=check,meta=meta,broad_index=z['broad_index'])
def matrix(name):
 path=MODEL/(name+'.npz')
 z=read(path,'indices','offset','values','sizes')
 shape=(UNION,int(z['indices'].max())+1)
 assert z['offset'].shape==(UNION+1,)and np.all(z['values']>0)
 matrix=csr_matrix((z['values'],z['indices'],z['offset']),shape=shape)
 matrix.sort_indices();assert matrix.has_canonical_format
 return matrix,z['sizes']
def terms(name,split,cap=None):
 a,n=matrix(name)
 d=a[split['donors']];q=a[split['query']]
 del a;gc.collect()
 df=np.bincount(d.indices,minlength=d.shape[1])
 cutoff=(len(split['donors'])if name=='core'else min(12000,int(len(split['donors'])*.10)))if cap is None else cap
 keys=np.flatnonzero((df>0)&(df<=cutoff))
 assert len(keys)>0
 d=d[:,keys];q=q[:,keys]
 d.sort_indices();q.sort_indices()
 assert d.has_canonical_format and q.has_canonical_format
 assert np.array_equal(np.bincount(d.indices,minlength=len(keys)),df[keys])
 meta=dict(vocabulary=len(keys),df_cap=cutoff,donor_entries=d.nnz,query_entries=q.nnz,
  queries_with_support=np.count_nonzero(np.diff(q.indptr)),columns=digest(keys.astype('i4')))
 return d,q,df[keys],n[split['query']],meta
def frequency_weights(d,q,df):
 weights=np.minimum(10.,np.log((d.shape[0]+1.)/(df+.5)))**1.12
 x,y=d.astype('f'),q.astype('f')
 for mat in (x,y):mat.data=(1.+.25*np.log(mat.data))*weights[mat.indices].astype('f')
 return x,y
def index_card():
 file=REPORT/'series_index.json'
 card=json.loads(file.read_text())
 assert card['inputs']==PINS and card['paths_source']==sha(HERE/'series_paths18.py')
 assert all(sha(MODEL/k)==v for k,v in card['files'].items())
 return sha(file)

