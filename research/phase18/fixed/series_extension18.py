"""Original fixed-catalogue Independent Prediction development cohort.

The original later benchmark uses exactly the same assay history, opening
year and training-only vocabulary as the supported_late development panel.
Only molecular information is projected into the chronological retrieval.
"""
from series_windows18 import *
import series_windows18 as windows
DIRECTION=(RUN/'inputs/fixed'if ON_CX3 else B/'direction')/'direction18.npz'
ORIGINAL=(RUN/'inputs/fixed'if ON_CX3 else SERIES)/'series_original.npz'
OLD_PINS={'series_original.npz':'53ec1b207b6bfb2b36a02c5bc8b576759719dbe1a79217fd91bb452c2166793e',
          'direction18.npz':'e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'}
def episode(slot):
 if slot<=5:return windows.roster(slot)
 assert slot==6
 z=windows.roster(5);q=np.arange(UNION,UNION+N,dtype='i4')
 z['query']=q
 z['meta'].update(slot=6,test_ligands=N,scoring_rows=digest(q),task='original_later_development')
 return z
def projection(filepath,vocabulary,items,counts,sizes):
 assert len(items)==len(counts)==sizes.sum()
 k=np.searchsorted(vocabulary,items).clip(max=len(vocabulary)-1)
 good=vocabulary[k]==items
 ids=k[good].astype('i4')
 weights=counts[good]
 n=np.bincount(np.repeat(np.arange(len(sizes)),sizes)[good],minlength=len(sizes))
 offset=np.r_[0,np.cumsum(n)].astype('i4')
 assert np.array_equal(vocabulary[ids],items[good])and offset[-1]==len(ids)==len(weights)
 compressed(filepath,indices=ids,values=weights,offset=offset,sizes=sizes.astype('i4'))
 return dict(keys=int(len(vocabulary)),occurrences=len(items),historical_match=len(ids))
def trial_terms(name,split,cap=None):
 if split['meta']['slot']<6:return windows.terms(name,split,cap)
 a,_=windows.matrix(name)
 z=read(MODEL/('legacy_'+name+'.npz'))
 n=z['sizes']
 assert np.array_equal(split['query'],UNION+np.arange(len(n)))
 d=a[split['donors']]
 q=csr_matrix((z['values'],z['indices'],z['offset']),shape=(len(n),a.shape[1]))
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
 return d,q,df[keys],n,meta
def prepare(slot,sign,fp,words,test=False):
 import series_prepare18 as build
 assert build.rdBase.rdkitVersion=='2024.03.4'
 files=[]
 if test:parts=[build.encode(words,fp[:,0],np.ones(len(words),bool))]
 else:
  raw=TEMP/'extension';raw.mkdir(parents=True,exist_ok=True)
  with build.ProcessPoolExecutor(max_workers=max(1,THREADS-1))as jobs:
   work=[jobs.submit(build.worker,b,0,words[b:b+1024],fp[b:b+1024,0].copy(),sign,raw)for b in range(0,len(words),1024)]
   first=[job.result()for job in work]
  parts=[read(raw/f'{b}.npz')for b in first]
 def field(k):return np.concatenate([p[k]for p in parts])
 pop=population(fp)
 desc=field('descriptor')
 assert desc.shape==(len(words),12)and np.isfinite(desc).all()
 files.append(compressed(MODEL/'legacy_descriptors.npz',descriptor=desc,population=pop))
 counts=field('counts');data={}
 for j,name in enumerate(LABELS):
  keys=read(MODEL/(name+'.npz'),'vocabulary')['vocabulary']
  out=MODEL/('legacy_'+name+'.npz')
  terms=field(name+'_term')if j<2 else field('cores')
  val=field(name+'_freq')if j<2 else np.ones(len(terms),'u1')
  size=counts[:,j]if j<2 else field('sizes')
  data[name]=projection(out,keys,terms,val,size)
  files.append(out)
 return files,data,pop
def population(fp):
 pop=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 value=np.empty((len(fp),5),'u2')
 for j in range(0,len(fp),2048):value[j:j+2048]=pop[fp[j:j+2048]].sum(2)
 return value
def searches(split,ask,pop):
 import series_search18 as search
 d=split['donors'];k=TOP['binary']
 fp=np.load(FP,mmap_mode='r')[split['broad_index'][d]]
 fd=read(MODEL/'descriptors.npz','population')['population'][d]
 assert len(ask)==len(split['query'])
 assert np.array_equal(population(fp),fd)
 pick=np.array([len(ask)-1,0,len(ask)//2,2])
 ids=np.empty((len(ask),2,k),'i4');values=np.empty(ids.shape,'f')
 for b in range(0,len(ask),1024):
  sl=slice(b,b+1024)
  ids[sl],values[sl]=search.binary(ask[sl],fp,pop[sl],fd,k)
  if b%5120==0:log('original five-view search',b,len(ask))
 assert ids.min()>=0 and ids.max()<len(d) and np.all(values<=1.00001)
 idx,val=search.binary(ask[pick],fp,pop[pick],fd,k)
 np.testing.assert_array_equal(idx,ids[pick]);np.testing.assert_array_equal(val,values[pick])
 bitcount=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 for i in pick:
  ab=bitcount[ask[i]&fp[ids[i]]].sum(3)
  sim=(2.*ab/(pop[i].astype('i4')+fd[ids[i]]).clip(1)).astype('f')
  mean=sim.mean(2);peak=sim.max(2)
  np.testing.assert_allclose(mean[0],values[i,0],atol=2.e-6)
  np.testing.assert_allclose((.52*sim[:,:,0]+.23*peak+.25*mean)[1],values[i,1],atol=2.e-6)
 del fp,fd
 record=dict(query=split['query'],donors=d,binary_id=ids,binary_sim=values)
 stats={}
 for name in LABELS:
  dm,qm,c,n,info=trial_terms(name,split)
  dm,qm=frequency_weights(dm,qm,c)
  ni,nv=search.sparse(qm,dm,TOP[name]);idx,val=search.sparse(qm[pick],dm,TOP[name])
  np.testing.assert_array_equal(idx,ni[pick]);np.testing.assert_array_equal(val,nv[pick])
  for i in pick:
   valid=ni[i]>=0
   if not valid.any():continue
   refs=dm[ni[i,valid]];x=qm.getrow(i)
   com=np.minimum(refs[:,x.indices].toarray(),x.data).sum(1)
   proof=.77*2.*com/(refs.sum(1).A1+x.sum())+.23*com/x.sum()
   np.testing.assert_allclose(nv[i,valid],proof,atol=2.e-6,rtol=2.e-5)
  info.update(present=np.sum(ni[:,0]>=0),max_score=float(np.max(nv)),mean_top=float(np.mean(nv[:,0])))
  record[name+'_id']=ni;record[name+'_sim']=nv;stats[name]=info
  log('matched original terms',name,info)
  del dm,qm;gc.collect()
 return record,stats
def main(test=False):
 global MODEL
 import series_search18 as search
 start=time.time();check_material()
 assert sha(ORIGINAL)==OLD_PINS[ORIGINAL.name]and sha(DIRECTION)==OLD_PINS[DIRECTION.name]
 split=episode(6)
 if test:
  assert not ON_CX3
  MODEL=windows.MODEL=TEMP/'fixture'
  split['query']=split['query'][:45];split['donors']=episode(1)['donors'][:600]
  index='fixture'
 else:
  assert ON_CX3
  index=index_card()
 search.probe()
 code={k:sha(HERE/k)for k in ('series_paths18.py','series_windows18.py','series_extension18.py','series_search18.py','series_prepare18.py','edit_index.py')}
 meta=dict(band=split['meta'],source=code,implementation=search.native()[1],index=index,inputs={**PINS,**OLD_PINS},sizes=TOP)
 sign=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
 z=read(ORIGINAL,'smiles_bytes','smiles_offset')
 edges=z['smiles_offset'];buf=z['smiles_bytes']
 words=[buf[i:j].tobytes().decode('utf8')for i,j in zip(edges[:-1],edges[1:])][:len(split['query'])]
 fp=read(DIRECTION,'fp')['fp'][:len(words)]
 paths,project,pop=prepare(6,sign,fp,words,test)
 record,summary=searches(split,fp,pop)
 if test:
  log('fixture verified',record['binary_id'].shape,project)
  return
 output=SERIES/'banks/interval_6.npz'
 compressed(output,**record)
 done('series_neighbors_6',[output]+paths,configuration=meta,terms=summary,projection=project,seconds=round(time.time()-start,2),
      note='Original later development molecules. No evaluation outcome or measured roster in source projection.')
 log('sealed original donor bank',sha(output))
if __name__=='__main__':main('--fixture'in sys.argv)
