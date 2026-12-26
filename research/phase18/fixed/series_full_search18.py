"""Original-benchmark-only rolling retrieval with resumable exact search."""
from series_full18 import *
import series_search18 as search
import series_full18 as full
def binary(split,sign,pop,folder):
 d=split['donors'];q=split['query'];k=TOP['binary']
 source=np.load(FP,mmap_mode='r')
 refs=source[split['broad_index'][d]]
 fd=pop[d]
 assert np.array_equal(fd,population(refs))
 ask=read(DIRECTION,'fp')['fp']if split['meta']['slot']==6 else source[split['broad_index'][q]]
 fq=pop[q]
 assert np.array_equal(fq,population(ask))
 ids=np.empty((len(ask),2,k),'i4');values=np.empty(ids.shape,'f')
 start=time.time()
 for b in range(0,len(ask),1024):
  sl=slice(b,b+1024);pack=folder/f'b{b:06d}.npz';state=pack.with_suffix('.json')
  found=False
  if state.exists()and pack.exists():
   card=json.loads(state.read_text());found=card['key']==sign and sha(pack)==card['sha']
  if not found:
   i,v=search.binary(ask[sl],refs,fq[sl],fd,k)
   put(pack,i=i,v=v);jwrite(state,dict(key=sign,sha=sha(pack)))
  z=read(pack);ids[sl]=z['i'];values[sl]=z['v']
  if b%5120==0:log('matched original five-view',b,len(ask),round(time.time()-start,1))
 assert ids.min()>=0 and ids.max()<len(d) and np.all(values<=1.00001)
 pick=np.array([len(ask)-1,0,len(ask)//2,2])
 ix,v=search.binary(ask[pick],refs,fq[pick],fd,k)
 np.testing.assert_array_equal(ix,ids[pick]);np.testing.assert_array_equal(v,values[pick])
 bitcount=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 for i in pick:
  ab=bitcount[ask[i]&refs[ids[i]]].sum(3)
  sim=(2.*ab/(fq[i].astype('i4')+fd[ids[i]]).clip(1)).astype('f')
  mean=sim.mean(2);peak=sim.max(2)
  np.testing.assert_allclose(mean[0],values[i,0],atol=2.e-6)
  np.testing.assert_allclose((.52*sim[:,:,0]+.23*peak+.25*mean)[1],values[i,1],atol=2.e-6)
 return dict(query=q,donors=d,binary_id=ids,binary_sim=values)
def sparse_neighbors(name,split):
 dm,qm,c,n,info=full_terms(name,split)
 dm,qm=frequency_weights(dm,qm,c)
 ni,nv=search.sparse(qm,dm,TOP[name])
 pick=np.array([len(n)-1,0,len(n)//2,2]);idx,val=search.sparse(qm[pick],dm,TOP[name])
 np.testing.assert_array_equal(idx,ni[pick]);np.testing.assert_array_equal(val,nv[pick])
 for i in pick:
  valid=ni[i]>=0
  if not valid.any():continue
  refs=dm[ni[i,valid]];x=qm.getrow(i)
  com=np.minimum(refs[:,x.indices].toarray(),x.data).sum(1)
  proof=.77*2.*com/(refs.sum(1).A1+x.sum())+.23*com/x.sum()
  np.testing.assert_allclose(nv[i,valid],proof,atol=2.e-6,rtol=2.e-5)
 info.update(present=np.sum(ni[:,0]>=0),max_score=float(np.max(nv)),mean_top=float(np.mean(nv[:,0])))
 log('matched original terms',name,info)
 return ni,nv,info
def main(test=False):
 assert SLOT in range(1,6)
 verify_full();start=time.time();search.probe()
 slot=(1,2,3,4,6)[SLOT-1]
 split=roster_full(slot)
 if test:
  # A structural fixture exercises both searches and their verification.
  # The first 700 and next 68 C/P23 molecules are not a timed episode.
  assert not ON_CX3
  split['query']=np.arange(700,768,dtype='i4');split['donors']=np.arange(700,dtype='i4')
  split['meta']['slot']=1
  index='test';full.F_MODEL=F_TEMP/'test';full.ALLW=768
  pop=population(np.load(FP,mmap_mode='r')[split['broad_index'][:768]])
 else:
  assert ON_CX3
  index=full_index_card()
  pop=read(F_MODEL/'descriptors.npz','population')['population']
 code={name:sha(HERE/name)for name in ('series_paths18.py','series_windows18.py','series_full18.py','series_full_search18.py','series_search18.py')}
 config=dict(band=split['meta'],source=code,implementation=search.native()[1],index=index,inputs=FULL_PINS,sizes=TOP)
 proof=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
 record=binary(split,proof,pop,F_TEMP/'banks'/proof[:16]);gc.collect()
 stats={}
 for name in LABELS:
  record[name+'_id'],record[name+'_sim'],stats[name]=sparse_neighbors(name,split)
  gc.collect()
 if test:
  log('verified C/P23 retrieval fixture',record['binary_id'].shape)
  return
 path=compressed(F_OUT/'banks'/f'interval_{slot}.npz',**record)
 done('series_wide_neighbors_'+str(slot),[path],configuration=config,terms=stats,seconds=round(time.time()-start,2),
   scope='Only original development C/P23. Chronological training windows are screened. The full historical baseline includes its undated training observations.')
 log('verified rolling C/P23 search',slot,sha(path))
if __name__=='__main__':main('--fixture'in sys.argv)
