"""Source-agnostic historical retrieval, stable candidate identifiers."""
import numpy as np,torch
BATCH=128
WIDTH=128
PROBE=32
@torch.inference_mode()
def identify(reference,candidates,query,device='cpu',depth=WIDTH):
 assert reference.shape[1]==query.shape[1]and np.all(np.diff(candidates)>0)
 assert depth<=len(candidates)and np.isfinite(query).all()
 n=len(query);gallery=torch.tensor(reference[candidates],device=device,dtype=torch.float32).T.contiguous()
 width=min(len(candidates),depth+24)
 scores=np.empty((n,depth),'f');ids=np.empty((n,depth),'i4')
 for i in range(0,n,BATCH):
  sl=slice(i,min(i+BATCH,n))
  q=query[sl];m=len(q)
  block=np.zeros((BATCH,q.shape[1]),'f');block[:m]=q
  cos=torch.from_numpy(block).to(device)@gallery
  top,index=torch.topk(cos[:m],width,dim=1,sorted=True)
  s=top.cpu().numpy();key=index.cpu().numpy()
  # When a tie extends past the oversampled depth, resolve it against
  # the entire historical bank. Never rank by a different query row.
  if width<len(candidates):
   for j in np.flatnonzero(s[:,depth-1]<=s[:,-1]):
    row=cos[j].cpu().numpy()
    sort=np.argsort(-row,kind='stable')[:width]
    key[j]=sort;s[j]=row[sort]
  k=np.lexsort((key,-s),axis=1)[:,:depth]
  scores[sl]=np.take_along_axis(s,k,axis=1);ids[sl]=candidates[np.take_along_axis(key,k,axis=1)]
 assert np.isfinite(scores).all()and (np.diff(scores,axis=1)<=0).all()
 assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
 return ids,scores
def fixture():
 rng=np.random.default_rng(377241)
 refs=rng.normal(size=(2667,192)).astype('f');refs[100:500]=refs[10]
 query=np.concatenate((refs[[10]],rng.normal(size=(163,192)).astype('f')))
 gallery=np.arange(3,2642,2)
 x,s=identify(refs,gallery,query,depth=128)
 raw=query@refs[gallery].T
 order=gallery[np.argsort(-raw,axis=1,kind='stable')[:,:128]]
 assert np.array_equal(x,order)
 ii=[0,35,2,35,161]
 y,g=identify(refs,gallery,query[ii],depth=128)
 np.testing.assert_array_equal(x[ii],y);np.testing.assert_array_equal(s[ii],g)
 print('verified full cosine, tie overflow and batch-order invariance')
if __name__=='__main__':fixture()
