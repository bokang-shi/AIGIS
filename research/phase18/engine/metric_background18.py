"""Cross-view history for learning nomination and measured-sign heads.

One actual complete, screened chemical bank. Document, chemical identity and
scaffold are excluded for every pseudo-query when constructing neighbours.
The only labels used by this builder are those of the retrieved history.
"""
from series_metric18 import *
from series_metric18 import TAG as METRIC
TRACE='a5817c4dc416630129d9ef1f88e683b24133dc349bb2142f4c0461309acb7be3'
TASK='metric_overlap'
def overlap(y,a,index,donor,fp,fpq,pop,lookup,batch=192):
 # Union of 48 neighbours on each side, with exact cross similarities.
 vals=[]
 for j in range(0,len(index),batch):
  sl=slice(j,j+batch)
  i=torch.as_tensor(index[sl],device=a.device).long()
  f=torch.as_tensor(fpq[sl],device=a.device)
  z=(y[i]*a[sl,None]).sum(2)
  r=lookup[f.long()].sum(2).float()
  v=[]
  for k in range(5):
   # Use a small integer byte lookup. Row 0 is the primary fingerprint.
   u=fp[:,k][i]&f[:,None,k,:]
   c=lookup[u.long()].sum(2).float()
   v.append(c/(r[:,k,None]+pop[:,k][i]-c).clamp_min(1))
  tan=torch.stack(v,-1)
  vals.append((z.cpu().numpy(),tan.cpu().numpy()))
 cosine,tanimoto=map(np.concatenate,zip(*vals))
 # The top-48 closure is exact on the union, not over the full database.
 # Preserve the first occurrence of a duplicate donor.
 avg=tanimoto.mean(2);focus=.45*tanimoto[:,:,0]+.30*tanimoto.max(2)+.25*avg
 blend=.38*avg+.23*focus+.39*cosine.clip(0.,1.)
 sharp=.35*avg+.4*focus+.25*cosine.clip(0.,1.)
 left=index[:,:PREFIX];right=index[:,PREFIX:]
 dup=(right[:,:,None]==left[:,None,:]).any(2)
 blend[:,PREFIX:][dup]=-1.
 ord=np.argsort(-blend,axis=1,kind='stable')[:,:PREFIX]
 take=lambda z:np.take_along_axis(z,ord,1)
 near=take(index);sim=take(blend);alt=take(sharp)
 assert (np.diff(np.sort(near,axis=1),axis=1)>0).all()
 assert (sim>0).all()and (np.diff(sim,axis=1)<=0).all()
 return evidence(donor,near,sim.astype('f2'),alt.astype('f2')),avg,cosine
def kernel(x,m,mat):
 for u in x.split(4096):u.copy_(transform(u,m,mat))
 return x
@torch.inference_mode()
def run():
 assert SCOPE=='publication' and LOCAL
 if (J/(TASK+'.json')).exists():verified(TASK);return
 tic=time.time();torch.cuda.set_per_process_memory_fraction(.63);torch.set_num_threads(2)
 torch.backends.cuda.matmul.allow_tf32=False
 assert sha(J/(METRIC+'.json'))==TRACE
 reg,block=filter_registry()
 proof=verified(METRIC)
 assert proof['dependencies']==sources()and proof['code']==sha(Path(__file__).with_name('series_metric18.py'))
 h=clean_history();n=len(h['index']);donor=donor_table(h,reg['bank'][4],n)
 z=read(M/'metric'/METRIC/'whitening_4.npz');assert z['allowed'].all()
 m,mat=[torch.as_tensor(z[k],device='cuda')for k in ('mean','transform')]
 y=kernel(loadraw(),m,mat)
 lookup=torch.as_tensor(np.unpackbits(np.arange(256,dtype='u1')[:,None],1).sum(1).astype('u1'),device=y.device)
 fp=signed_array(D/'prints.npy',FPRINT)[h['index']]
 fpbank=torch.as_tensor(fp,device=y.device)
 pop=torch.empty((n,5),device=y.device)
 for g in range(0,n,2048):
  sl=slice(g,g+2048)
  pop[sl]=lookup[fpbank[sl].long()].sum(2).float()
 files=[];allowed=torch.as_tensor(reg['keep'][4],device=y.device)
 code=sha(Path(__file__))
 for name in (*DOMAINS,'training'):
  train=name=='training'
  if not train:
   test=kernel(late(name),m,mat)
   fpq=read(I/'evaluation'/(name+'.npz'),'five')['five']
   metric=read(BASE/METRIC/(name+'_4.npz'),'origin','index','sim')
  for g,data in batches(name):
   f=BASE/TASK/name/f'm{g:06d}.npz'
   ix=data['origin'];ti=data['index'][:,:PREFIX]
   if f.exists():
    v=read(f,'code','origin');assert str(v['code'])==code and np.array_equal(v['origin'],ix)
    files.append(f);continue
   a=y[torch.as_tensor(ix,device=y.device).long()]if train else test[torch.as_tensor(ix,device=y.device).long()]
   u=fp[ix]if train else fpq[ix]
   if train:
    assert np.array_equal(reg['origin'][g:g+len(ix)],ix)
    wi,sim=block_search(a,y,ix,block,allowed)
    sim=sim.astype('f2')
   else:
    assert np.array_equal(metric['origin'][ix],ix)
    wi=metric['index'][ix];sim=metric['sim'][ix]
   comb,avg,cos=overlap(y,a,np.column_stack((ti,wi)),donor,fpbank,u,pop,lookup)
   np.testing.assert_allclose(avg[:,:PREFIX],data['sim'][:,:PREFIX],atol=.00028)
   np.testing.assert_allclose(cos[:,PREFIX:],sim,atol=.00028)
   ana=evidence(donor,ti,data['sim'][:,:PREFIX],data['focus'][:,:PREFIX])
   iso=vote(donor,wi,sim)
   ids,values=[np.stack(t,1)for t in zip(ana,iso,comb)]
   assert np.all(reg['bank'][4,ids]|(ids<0))
   save(f,ids=ids.astype('i2'),features=values.astype('f2'),origin=ix,code=code,metric=TRACE)
   files.append(f)
   if g%24576==0:stamp(name,g,round(time.time()-tic,1),md())
  if not train:del test,metric,fpq
 done(TASK,files,code=code,training=TRACE,seconds=time.time()-tic,recipe='document and scaffold excluded, complete screened library',
      donor=sha(Path(__file__).with_name('role_chem18.py')),views=['fingerprints','whitened','dual'])
if __name__=='__main__':run()
