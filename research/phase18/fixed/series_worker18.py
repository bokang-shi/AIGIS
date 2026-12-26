"""Resumable CPU export of matched historical candidate and evidence tensors."""
from series_locations18 import *
from series_basis18 import *
from concurrent.futures import ThreadPoolExecutor,as_completed
def memory():
 if os.name=='nt':
  import psutil
  return int(psutil.Process().memory_info().rss/2**20)
 import resource
 return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
def source_code():
 return {name:sha(HERE/name)for name in ('bench.py','series_paths18.py','series_windows18.py','series_extension18.py',
    'series_full18.py','series_locations18.py','series_worker18.py','series_basis18.py','study_priors18.py','fragment_priors18.py')}
def engine_args(wide,slot):
 split=roster_full(slot)if wide else episode(slot)
 path,data,stamp=bank_check(wide,slot)
 assert data['configuration']['band']==split['meta']
 bank=read(path)
 assert np.array_equal(bank['query'],split['query'])and np.array_equal(bank['donors'],split['donors'])
 for k,w in TOP.items():
  assert bank[k+'_id'].shape[-1]==w and bank[k+'_sim'].shape==bank[k+'_id'].shape
  assert np.all(bank[k+'_id']<len(split['donors']))and np.all(bank[k+'_id']>=-1)
  assert np.all(np.diff(bank[k+'_sim'],axis=-1)<=0.)
 extra=None
 if slot==6:
  assert sha(BASE)==BASE_SHA
  extra=read(BASE,'ids')['ids']
  assert extra.shape==(len(split['query']),72)
 if wide:
  assert sha(DIRECTION)==OLD_PINS[DIRECTION.name]and sha(WIDE)==FULL_PINS[WIDE.name]
 else:assert sha(SOURCE)==PINS[SOURCE.name]
 model=F_MODEL if wide else MODEL
 path=model/('legacy_descriptors.npz'if not wide and slot==6 else'descriptors.npz')
 d=read(path)
 idx=split['query']if wide or slot<6 else np.arange(N)
 desc=np.column_stack((d['descriptor'][idx],d['population'][idx])).astype('f2')
 return split,bank,extra,desc,stamp
def engine(split,bank,extra,desc,stamp,test=False):
 start=time.time();n=len(split['query']);nd=len(split['donors'])
 wide=bool(split.get('wide',False));slot=split['meta']['slot']
 assert not wide or slot in F_COUNTS
 meta=dict(input_receipt=stamp,source=source_code(),base=BASE_SHA if slot==6 else None,nomination=NOM,band=split['meta'],test=test)
 signature=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
 out=(F_TEMP if wide else TEMP)/'roles'/signature[:22]
 out.mkdir(parents=True,exist_ok=True)
 target=out/'roles.f16'
 tables,summary=build_tables(split)
 log('verified historical programs',role(wide),slot,summary['programs'],'MiB',memory())
 sample=np.unique(np.array([0,3,n//2,n-1,9,1],dtype='i4'))
 check,layout=role_block(*tables,bank,sample,nd,extra)
 width=check['ids'].shape[1];count=check['X'].shape[2]
 shape=(n,width,count)
 assert width==K+(72 if extra is not None else 0)
 capacity=int(np.prod(shape))*2
 if not target.exists()or target.stat().st_size!=capacity:
  with target.open('wb')as f:f.truncate(capacity)
 # Set one sparse row at a time into disjoint byte ranges. Reuse a block
 # only after validating all bytes and the exact source signature.
 step=16 if test else BLOCK
 def process(first):
  stop=min(first+step,n);rows=np.arange(first,stop)
  offset=first*width*count*2
  size=(stop-first)*width*count*2
  file=out/f'part_{first:06d}.npz';info=file.with_suffix('.json')
  if file.exists()and info.exists():
   proof=json.loads(info.read_text())
   if proof.get('signature')==signature and proof['labels']==sha(file):
    with target.open('rb')as f:
     f.seek(offset)
     if proof['digest']==hashlib.sha256(f.read(size)).hexdigest():return first,file,True
  part,labels=role_block(*tables,bank,rows,nd,extra)
  assert labels==layout
  value=np.ascontiguousarray(part.pop('X'));assert value.nbytes==size
  with target.open('r+b')as f:
   f.seek(offset);written=f.write(memoryview(value));assert written==size
  put(file,**part)
  jwrite(info,dict(signature=signature,labels=sha(file),digest=digest(value)))
  return first,file,False
 results=[];workers=max(1,min(6,THREADS))
 with ThreadPoolExecutor(max_workers=workers)as pool:
  jobs=[pool.submit(process,b)for b in range(0,n,step)]
  for job in as_completed(jobs):
   results.append(job.result())
   if len(results)%32==0:log('finished role blocks',len(results),len(jobs),round(time.time()-start,1),'MiB',memory())
 results.sort()
 def field(k):return np.concatenate([read(file,k)[k]for _,file,_ in results])
 slate={k:field(k)for k in ('ids','top','context')}
 matrix=np.memmap(target,dtype='f2',mode='r',shape=shape)
 for k in slate:np.testing.assert_array_equal(check[k],slate[k][sample])
 np.testing.assert_array_equal(check['X'],matrix[sample])
 validate(slate['ids'][:,:K],tables[0]['eligible'])
 if slot==6:
  np.testing.assert_array_equal(slate['ids'][:,K:],extra)
 # Explicit independence checks. Candidate evidence on separately appended
 # slots cannot change natural nomination or any shared feature column.
 for i in sample:
  single,labels=role_block(*tables,bank,np.array([i]),nd,None)
  assert labels==layout
  np.testing.assert_array_equal(single['ids'][0],slate['ids'][i,:K])
  np.testing.assert_array_equal(single['X'][0],matrix[i,:K])
  np.testing.assert_array_equal(single['context'][0],slate['context'][i])
  np.testing.assert_array_equal(single['top'][0],slate['top'][i])
  if extra is not None:
   left,right=np.where(slate['ids'][i,:K,None]==extra[i][None,:])
   np.testing.assert_array_equal(matrix[i,left],matrix[i,K+right])
 full=hashlib.sha256()
 with target.open('rb')as f:
  for first,path,_ in results:
   proof=json.loads(path.with_suffix('.json').read_text())
   buf=f.read(min(n-first,step)*width*count*2)
   full.update(buf)
   assert hashlib.sha256(buf).hexdigest()==proof['digest']
  assert not f.read(1)
 if test:
  log('verified matrix',matrix.shape,'reused',sum(bool(v)for _,_,v in results))
  return full.hexdigest()
 slate.update(query=split['query'],descriptors=desc,support=tables[0]['slots']['mass'].astype('i4'),eligible=tables[0]['eligible'])
 out=compressed(paths(wide,slot)/'slates.npz',**slate)
 done(receipt(wide,slot),[out],role=role(wide),band=split['meta'],summary=summary,layout=layout,matrix=str(target),
   shape=shape,matrix_digest=full.hexdigest(),specification=meta,signature=signature,singleton_matches=len(sample),peak_mib=memory(),
   cached=sum(bool(r)for _,_,r in results),workers=workers,seconds=round(time.time()-start,2),
   scope='Independent candidate generation. No query outcomes or evaluation pair rosters used. Last 72 columns if present are separate native lookups.')
 log('verified role matrix',shape,full.hexdigest(),time.time()-start)
def test_engine():
 import series_full18 as wide
 import series_full_search18 as search
 assert not ON_CX3
 split=roster_full(6)
 support=split['broad_index'][:700]
 split['train']=np.flatnonzero(np.isin(read(DIRECTION,'assay_lig')['assay_lig'],support)).astype('i4')
 split['query']=np.arange(700,768,dtype='i4')
 split['donors']=np.arange(700,dtype='i4')
 wide.F_MODEL=F_TEMP/'test';wide.ALLW=768
 pop=population(np.load(FP,mmap_mode='r')[split['broad_index'][:768]])
 split['meta']['slot']=1
 record=search.binary(split,'fixturev1',pop,F_TEMP/'basis_fixture')
 split['meta']['slot']=6
 for name in LABELS:record[name+'_id'],record[name+'_sim'],_=search.sparse_neighbors(name,split)
 extra=read(BASE,'ids')['ids'][:68]
 first=engine(split,record,extra,None,'fixture',True)
 assert first==engine(split,record,extra,None,'fixture',True)
def main():
 if '--test'in sys.argv:return test_engine()
 assert ON_CX3
 wide='--wide'in sys.argv
 slot=slot_ids(wide)[SLOT-1]
 assert SLOT>=1
 engine(*engine_args(wide,slot))
if __name__=='__main__':main()
