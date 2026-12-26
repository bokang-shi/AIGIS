"""Fit one unfolded dictionary on the historical structures only.

A ligand contributes one document frequency per raw motif, whether repeated
once or 31+ times. Thresholds, channel ceilings and weighting are fixed before
development scoring. Each accepted occurrence also has a folded counterpart
using the same IDF and lengths to isolate extra information from the vocabulary.
"""
from bench import *
from motif_features18 import FIELDS,TYPES,H,TOTAL,CACHE,MODEL,inventory,ROLE
from series_paths18 import digest,compressed
import gc
LIMITS=(520000,260000,160000,160000)
MIN_SUPPORT=4
NUM_FOLD=2048
def scorecards(j):return 'motif_vocab_'+FIELDS[j]
def locate(j):
 return MODEL/('dictionary_'+FIELDS[j]+'.npz'),CACHE/'csr'/FIELDS[j]
def build_vocab(z,cut,training,limit,min_support=MIN_SUPPORT):
 # Slice precedes unique(), score and truncation. Ties use raw identifier order.
 values,counts=np.unique(z[:cut],return_counts=True)
 found=len(values)
 ok=np.flatnonzero(counts>=min_support)
 threshold=len(ok)
 if len(ok)>limit:
  ok=np.sort(ok[np.argsort(-counts[ok],kind='stable')[:limit]])
 v=values[ok];df=counts[ok].astype('i4')
 assert len(v)>0 and df.min()>=min_support and df.max()<=training and np.all(v[1:]>v[:-1])
 idf=(1.+np.log((training+.5)/(df+.5)))**.35
 # Atom-pair/torsion IDs use low bits for highly redundant atom codes.
 # Mix all bits to avoid handing the folded control an artificial defect.
 h=v.astype('u8')
 h^=h>>np.uint64(30);h*=np.uint64(0xbf58476d1ce4e5b9)
 h^=h>>np.uint64(27);h*=np.uint64(0x94d049bb133111eb)
 h^=h>>np.uint64(31)
 folded=(h%NUM_FOLD).astype('i4')
 return dict(value=v,df=df,idf=idf.astype('f'),folded=folded),dict(unique=found,passing=threshold,kept=len(v),folded_buckets=len(np.unique(folded)))
def project(z,tf,sizes,vocab):
 v=vocab['value'];loc=np.searchsorted(v,z)
 loc[loc==len(v)]=len(v)-1
 keep=v[loc]==z
 query=np.repeat(np.arange(len(sizes),dtype='i4'),sizes)[keep]
 index=loc[keep].astype('i4')
 mass=vocab['idf'][index]*(1.+.25*np.log(tf[keep].astype('f')))
 denom=np.bincount(query,weights=mass*mass,minlength=len(sizes))
 weight=(mass/np.sqrt(denom[query])).astype('f2')
 n=np.bincount(query,minlength=len(sizes)).astype('i4')
 assert np.all(weight>0) and np.all(n<=sizes)
 assert np.max(np.abs(np.bincount(query,weights=weight.astype('f')**2,minlength=len(sizes))-(n>0)),initial=0)<.002
 return index,weight,n
def summarize(raw,kept):
 return dict(structures=len(raw),represented=np.count_nonzero(kept),unrepresented=np.count_nonzero(kept==0),
    raw=int(raw.sum()),retained=int(kept.sum()),retained_fraction=kept.sum()/raw.sum(),
    quantiles=np.quantile(kept,[0,.1,.25,.5,.75,.9,.99,1]).tolist())
def main(j):
 assert ON_CX3 and 0<=j<4
 t=time.time();shards,receipts=inventory();name=FIELDS[j]
 out,path=locate(j);path.mkdir(parents=True,exist_ok=True)
 raw=np.empty(TOTAL,'i4');status=np.empty(TOTAL,'i1')
 for a,b,p in shards:
  v=read(p,'sizes','status');raw[a:b]=v['sizes'][:,j];status[a:b]=v['status']
 assert np.all(raw[status<0]==0)
 cut=int(raw[:H].sum());total=int(raw.sum());assert 0<cut<total<2**31
 z=np.empty(total,TYPES[j]);tf=np.empty(total,'u1')
 sz=0
 for a,b,p in shards:
  v=read(p,name+'_id',name+'_tf');n=int(raw[a:b].sum())
  z[sz:sz+n]=v[name+'_id'];tf[sz:sz+n]=v[name+'_tf'];sz+=n
 assert sz==total and tf.min()>0 and tf.max()<=31
 log('raw term inventory',name,cut,total,round(time.time()-t,1))
 vocab,info=build_vocab(z,cut,H,LIMITS[j])
 compressed(out,**vocab)
 log('training dictionary',name,info,round(time.time()-t,1))
 idx=np.empty(total,'i4');w=np.empty(total,'f2');kept=np.empty_like(raw)
 n=k=0
 for a,b,_ in shards:
  q=n+int(raw[a:b].sum())
  i,v,sizes=project(z[n:q],tf[n:q],raw[a:b],vocab)
  idx[k:k+len(i)]=i;w[k:k+len(i)]=v;kept[a:b]=sizes
  n=q;k+=len(i)
 assert n==total and kept[:H].sum()==vocab['df'].sum()
 del z,tf;gc.collect()
 ptr=np.r_[0,np.cumsum(kept,dtype='i4')].astype('i4')
 assert ptr[-1]==k
 tensors=dict(ptr=ptr,index=idx[:k],weight=w[:k],status=status)
 sig={}
 for key,x in tensors.items():
  f=path/(key+'.npy');atomic(f,lambda fp:np.save(fp,x,allow_pickle=False))
  sig[key]=sha(f)
  y=np.load(f,mmap_mode='r',allow_pickle=False);assert y.shape==x.shape and y.dtype==x.dtype
  for i in range(0,len(x),2000000):assert np.array_equal(y[i:i+2000000],x[i:i+2000000])
  del y
 notes=dict(training=summarize(raw[:H],kept[:H]),development_structures=summarize(raw[H:],kept[H:]))
 done(scorecards(j),[out],role=ROLE,channel=name,receipts=receipts,method=sha(Path(__file__)),limit=LIMITS[j],
   min_support=MIN_SUPPORT,nfold=NUM_FOLD,reference=H,development=N,labels=0,dictionary=info,cache=sig,
   fields=notes,seconds=time.time()-t)
 log('verified sparse molecular tokens',name,notes,round(time.time()-t,1))
def verified(j):
 v,root=locate(j);receipt=REPORT/(scorecards(j)+'.json')
 r=json.loads(receipt.read_text())
 assert r['role']==ROLE and r['channel']==FIELDS[j] and r['method']==sha(Path(__file__))
 assert r['files'][v.name]==sha(v)and r['min_support']==MIN_SUPPORT and r['reference']==H and r['labels']==0
 data={}
 for key,signature in r['cache'].items():
  f=root/(key+'.npy')
  assert sha(f)==signature
  data[key]=np.load(f,mmap_mode='r',allow_pickle=False)
 assert data['ptr'].shape==(TOTAL+1,)and data['ptr'][-1]==len(data['index'])==len(data['weight'])
 return data,read(v),sha(receipt),r['receipts']
def fixture():
 for j,t in enumerate(TYPES):
  z=np.asarray([13,15,17,13,17,23,13,15,17,19,19,19,2**(np.dtype(t).itemsize*8)-1],t)
  tf=np.arange(1,len(z)+1,dtype='u1');n=np.array([3,3,0,3,1,1,1,1],dtype='i4')
  v,c=build_vocab(z,9,4,3,2);rep=dict(v)
  np.testing.assert_array_equal(v['value'],[13,15,17]);np.testing.assert_array_equal(v['df'],[3,2,3])
  i,w,x=project(z,tf,n,v);np.testing.assert_array_equal(x,[3,2,0,3,0,0,0,0])
  i0,w0,x0=project(z[:6],tf[:6],n[:2],v)
  np.testing.assert_array_equal(i0,i[:5]);np.testing.assert_array_equal(w0,w[:5])
  z[9:]=15
  v0,_=build_vocab(z,9,4,3,2)
  for key in v:np.testing.assert_array_equal(v0[key],rep[key])
  t0,_=build_vocab(z,9,4,1,2);assert t0['value'][0]==13
 print('passed unseen terms, empty rows, tie breaks, historical-only fitting and batch checks for four channels')
if __name__=='__main__':fixture()if '--fixture'in sys.argv else main(SLOT-1)
