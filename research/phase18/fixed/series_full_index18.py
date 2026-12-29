"""Unlabelled legacy structure index for the full historical C/P23 baseline."""
from series_full18 import *
import series_prepare18 as build
def structures():
 words=[]
 for f in (WIDE,ORIGINAL):
  z=read(f,'smiles_bytes','smiles_offset');e=z['smiles_offset'];v=z['smiles_bytes']
  words.extend(v[a:b].tobytes().decode('utf8')for a,b in zip(e[:-1],e[1:]))
 idx=read(WIDE,'broad_index','fingerprint_digest')
 assert len(words)==ALLW and len(idx['broad_index'])==M
 data=np.load(FP,mmap_mode='r')
 x=np.empty((ALLW,5,256),'u1')
 for first in range(0,M,2048):
  sl=slice(first,min(first+2048,M))
  x[sl]=data[idx['broad_index'][sl]]
 x[M:]=read(DIRECTION,'fp')['fp']
 assert str(idx['fingerprint_digest'])==digest(np.array([hashlib.sha256(row).hexdigest()for row in x[:M,0]],'S64'))
 return words,x,idx['broad_index']
def store(path,ids,values,sizes,split):
 cut=int(sizes[:split].sum());assert sizes.sum()==len(ids)==len(values)
 vocab,index=np.unique(ids[:cut],return_inverse=True)
 index=index.ravel().astype('i4')
 extra=ids[cut:];q=np.searchsorted(vocab,extra).clip(max=len(vocab)-1)
 good=vocab[q]==extra;shift=q[good].astype('i4')
 w=values[cut:][good];n=len(sizes)-split
 size=np.bincount(np.repeat(np.arange(n),sizes[split:])[good],minlength=n)
 offset=np.r_[0,np.cumsum(np.r_[sizes[:split],size])].astype('i4')
 assert offset[-1]==cut+len(w)==len(index)+len(shift)
 assert np.array_equal(vocab[index],ids[:cut])and np.array_equal(vocab[shift],extra[good])
 compressed(path,indices=np.r_[index,shift],values=np.r_[values[:cut],w],sizes=sizes.astype('i4'),
   offset=offset,num_terms=np.array(len(vocab),'i4'),vocabulary=vocab)
 return dict(features=len(vocab),donor_occurrences=cut,query_matches=len(w),query_occurrences=len(extra))
def main(test=False):
 verify_full();start=time.time()
 assert build.rdBase.rdkitVersion=='2024.03.4'
 if test:
  assert not ON_CX3
  s=roster_full(1);print(s['meta'])
  f=read(WIDE,'smiles_bytes','smiles_offset','broad_index')
  words=[f['smiles_bytes'][a:b].tobytes().decode('utf8')for a,b in zip(f['smiles_offset'][:768],f['smiles_offset'][1:769])]
  x=np.load(FP,mmap_mode='r')[f['broad_index'][:768]]
  pack=build.encode(words,x[:,0],np.ones(len(x),bool))
  for j,name in enumerate(LABELS):
   ids=pack[name+'_term']if j<2 else pack['cores']
   v=pack[name+'_freq']if j<2 else np.ones(len(ids),'u1')
   size=pack['counts'][:,j]if j<2 else pack['sizes']
   log('verified fixture',name,store(F_TEMP/'test'/(name+'.npz'),ids,v,size,700))
  for j in F_COUNTS:
   u=roster_full(j);d=training_full(u)
   print(j,len(d['lig']),u['meta']['undated'])
  return
 assert ON_CX3
 words,x,rows=structures()
 code={file:sha(HERE/file)for file in ('series_full_index18.py','series_full18.py','series_prepare18.py','edit_index.py','series_paths18.py')}
 sign=hashlib.sha256(json.dumps(dict(assets=FULL_PINS,source=code),sort_keys=True).encode()).hexdigest()
 raw=F_TEMP/'raw';raw.mkdir(parents=True,exist_ok=True)
 files=[]
 step=2048
 with build.ProcessPoolExecutor(max_workers=max(1,THREADS-1))as pool:
  work=[pool.submit(build.worker,i,0,words[i:i+step],x[i:i+step,0].copy(),sign,raw)for i in range(0,ALLW,step)]
  for job in build.as_completed(work):
   first=job.result();files.append((first,raw/f'{first}.npz'))
   if len(files)%16==0:log('verified historical blocks',len(files),len(work),round(time.time()-start,1))
 assert len(files)==len(work)
 del words;gc.collect()
 files.sort()
 def field(name):return np.concatenate([read(f,name)[name]for _,f in files])
 stat={};paths=[]
 desc=field('descriptor');count=field('counts')
 assert desc.shape==(ALLW,12)and np.isfinite(desc).all()
 paths.append(compressed(F_MODEL/'descriptors.npz',descriptor=desc,population=population(x)))
 del x;gc.collect()
 for j,name in enumerate(LABELS[:2]):
  path=F_MODEL/(name+'.npz')
  stat[name]=store(path,field(name+'_term'),field(name+'_freq'),count[:,j],M)
  paths.append(path);gc.collect();log(name,stat[name])
 # The registered cut packet omits the embargoed training identities.
 # Re-encode *all* C/P23 structures here under the original training role.
 all_keys=field('cores');sizes=field('sizes')
 assert len(all_keys)==sizes.sum()and len(sizes)==ALLW
 path=F_MODEL/'core.npz';paths.append(path)
 stat['core']=store(path,all_keys,np.ones(len(all_keys),'u1'),sizes,M)
 done('series_wide_index',paths,inputs=FULL_PINS,declaration=sha(HERE/'series_full18.py'),signature=sign,source=code,stats=stat,
      engine=build.rdBase.rdkitVersion,seconds=round(time.time()-start,2),historical=M,original=N,
      scope='Isolated C/P23 training and original later molecular views, no held or reserved labels.')
 log('verified full historical index',stat['core'])
if __name__=='__main__':main('--fixture'in sys.argv)
