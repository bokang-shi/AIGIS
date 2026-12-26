"""Small chemical integration tests with frozen historical training fixtures."""
from series_basis18 import *
import series_full18 as full,series_full_search18 as full_search
def basis_fixture():
 assert not ON_CX3
 # Stage a small retrospective lookup without using any evaluation outcome.
 split=roster_full(6)
 support=split['broad_index'][:700]
 split['train']=np.flatnonzero(np.isin(read(DIRECTION,'assay_lig')['assay_lig'],support)).astype('i4')
 split['query']=np.arange(700,768,dtype='i4')
 split['donors']=np.arange(700,dtype='i4')
 full.F_MODEL=F_TEMP/'test';full.ALLW=768
 pop=population(np.load(FP,mmap_mode='r')[split['broad_index'][:768]])
 split['meta']['slot']=1
 record=full_search.binary(split,'fixturev1',pop,F_TEMP/'basis_fixture')
 split['meta']['slot']=6
 for name in LABELS:record[name+'_id'],record[name+'_sim'],_=full_search.sparse_neighbors(name,split)
 tables,meta=build_tables(split)
 rows=np.arange(68);n=len(support)
 primary,labels=role_block(*tables,record,rows,n)
 ext=primary['ids'][:,:72].copy()
 ext[0,-1]=-1
 alternate,info=role_block(*tables,record,rows[::-1],n,ext)
 assert labels==info
 for field in ('context','top'):np.testing.assert_array_equal(primary[field],alternate[field][::-1])
 for field in ('ids','X'):
  np.testing.assert_array_equal(primary[field],alternate[field][::-1,:K])
  np.testing.assert_array_equal(primary[field][:,:71],alternate[field][::-1,K:K+71])
 assert not alternate['X'][-1,-1].any()
 for j in (0,11,67):
  single,_=role_block(*tables,record,np.array([j]),n)
  for k in primary:np.testing.assert_array_equal(single[k][0],primary[k][j])
 log('fixture verified',primary['X'].shape,len(labels['context']),meta['programs'])
 return tables,record,primary,labels
if __name__=='__main__':basis_fixture()
