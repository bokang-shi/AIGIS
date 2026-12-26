"""Rank a dated external human contact reference without using query outcomes.

The roster and cut date are fixed. Reference accessions with no usable paired
chemistry still compete through the transfer operator. Raw retrieval cannot
assign evidence to an accession without its own contact. No query neighbours
are consulted, even when scoring many molecules in one call.
"""
from structure_bank18 import *
PANELS_LATE={
 'offaxis':('f328432fb4a40a3f03143794fe40cc687d977d94526ee37db4f97bacfe51a232',2951),
 'supported_late':('4e92b86890e8135c536a9825b56b70347109680e5c1ed06d2693f9f527f077fc',45119)}
PRESENCE='4a5c810745e0ef2813a961b155a896859c5c09c1ad4cabdc9e15b41c87b24e3f'
DOMAINS=tuple(PANELS_LATE)
def tasks():
 yield from ((k,h)for h in ('direct',*HEAD)for k in DOMAINS)
def registered(name):
 h,n=PANELS_LATE[name]
 p=I/'evaluation'/(name+'.npz')
 assert sha(p)==h
 d=read(p,'five','conn','neutral','year','q_year_max')
 assert d['five'].shape==(n,5,256)and d['year'].min()==2024 and d['q_year_max'].max()==2025
 return d
def admitted(k):
 p=M/'structure23'/(k+'.npz')
 t='templates_'+('background'if k=='background'else 'kernel_'+k)
 assert load(J/(t+'.json'))['files'][p.relative_to(R).as_posix()]==sha(p)
 z=read(p);assert str(z['bank'])==BANK and str(z['axis'])==str(axis()['axis_sha256'])
 return z
def active_bank():
 p=A/'date/deploy/common.npz';assert sha(p)==PRESENCE
 return read(p,'group')['group']==2
def rank(s,n):
 # Use the smallest accession index at the boundary of a tied group.
 assert s.ndim==2 and 1<=n<s.shape[1]
 cut=np.partition(s,s.shape[1]-n,axis=1)[:,-n:]
 t=cut.min(1,keepdims=True)
 equal=s==t;above=s>t
 use=above|(equal&(equal.cumsum(1,dtype='i4')<=(n-above.sum(1))[:,None]))
 z=np.where(use)[1].reshape(len(s),n)
 ix=np.argsort(-np.take_along_axis(s,z,1),kind='stable',axis=1)
 top=np.take_along_axis(z,ix,1)
 val=np.take_along_axis(s,top,1)
 assert np.isfinite(val).all() and np.all(np.diff(val,axis=1)<=0)
 return top.astype('i2'),val
def compact(s,n):
 # For the 20,429-way operator use exact top-k, sorting boundary ties
 # deterministically. Large CPU blocks avoid repeated library setup.
 import torch
 x=torch.from_numpy(np.ascontiguousarray(s,dtype='f'))
 vals,idx=x.topk(n+1,1)
 pick=idx[:,:n].numpy();scores=vals[:,:n].numpy()
 equal=(vals[:,1:]==vals[:,:-1]).any(1).numpy()
 if equal.any():
  ix=np.argsort(-s[equal],axis=1,kind='stable')[:,:n]
  pick[equal]=ix;scores[equal]=np.take_along_axis(s[equal],ix,axis=1)
 assert np.isfinite(scores).all()
 return pick.astype('i2'),scores
def align(v,z):
 d=np.unique(v['recipient']);assert np.array_equal(d,z['donors'])
 first=np.r_[0,np.flatnonzero(np.diff(v['recipient']))+1]
 assert len(d)==len(first) and np.array_equal(v['recipient'][first],d)
 return d,first
def reference(q,model):
 v,z=model
 d,start=align(v,z)
 ref=bits(v['fp']);mass=z['population']
 assert np.array_equal(mass,ref.sum(2))
 key=v['neutral'].astype('U14')
 _,inv=np.unique(np.r_[key,q['neutral'],q['conn']],return_inverse=True)
 aid=np.ravel(inv);k=len(key);u=aid[:k];n=len(q['five'])
 nr=aid[k:k+n];co=aid[k+n:]
 degree=np.diff(np.r_[start,len(v['entity'])]).astype('f')
 i=v['entity'];role=v['frequency'].astype('f')
 mu,sd,near=z['bg'].T
 base=.13*np.log1p(degree)
 density=1./(1.+.17*np.log(role))
 for j in range(0,n,256):
  sl=slice(j,j+256)
  first,mix,alias=similarities(q['five'][sl],ref,mass)
  same=(nr[sl,None]==u[None,:])|(co[sl,None]==u[None,:])
  omit=alias|same
  first[omit]=0.;mix[omit]=0.
  # Query-relative values are computed over a fixed template library.
  m=mix.mean(1)[:,None];s=mix.std(1)[:,None].clip(.026)
  novelty=((mix-mu)/sd.clip(.026)).clip(0.,12.)
  strength=((mix-m)/s).clip(0.,12.)
  adjusted=(novelty*.42+strength*.42+((mix-.5*near).clip(0.,1.)*4.2)) *density
  adjusted[omit]=0.
  def high(x):return np.maximum.reduceat(x[:,i],start,axis=1)
  raw=high(mix)
  scale=1./(1.+base[None,:])
  kernel=high(adjusted)*scale
  shuffled=high(adjusted[:,z['perm']])*scale
  # The permutation is applied after the veto. It preserves actual observations
  # per reference receptor but disconnects the molecule and the contact.
  values=dict(radius=high(first),template=raw,corrected=kernel,decoy=shuffled)
  yield j,values,omit.sum(1).astype('i4'),mix.max(1)
def blank(name,arm,n):
 depth=184 if name=='offaxis'else 48
 return dict(top=np.empty((n,depth),'i2'),values=np.empty((n,depth),'f2'),unsupported=np.empty((n,depth),'i2'),
   extra_values=np.empty((n,depth),'f2'))
def record(dst,sl,idx,values,ix,extra):
 dst['top'][sl]=idx;dst['values'][sl]=values
 dst['unsupported'][sl]=ix;dst['extra_values'][sl]=extra
def raw_scores(name,v,b,q,known):
 d=b['donors'];held=~known[d];n=len(q['five']);masks=[];best=[];store={};sparse=[]
 for j,channels,count,nearest in reference(q,(v,b)):
  masks.append(count);best.append(nearest)
  sl=slice(j,j+len(count))
  for k,x in channels.items():
   if k not in store:store[k]=blank(name,k,n)
   depth=store[k]['top'].shape[1]
   u,y=rank(x,depth);a,z=rank(x[:,held],depth)
   record(store[k],sl,d[u],y,d[held][a],z)
   if k in ('corrected','decoy'):
    if not sparse or sparse[-1][0]!=j:sparse.append((j,{}))
    sparse[-1][1][k]=(u,y)
  if j%8192==0:stamp(name,'template',j,n)
 common=dict(omitted=np.concatenate(masks),nearest=np.concatenate(best))
 short={k:np.concatenate([c[k][0]for j,c in sparse])for k in ('corrected','decoy')}
 short.update({k+'_score':np.concatenate([c[k][1]for j,c in sparse])for k in ('corrected','decoy')})
 return store,common,short
def propagate(name,arm,v,k,known,short):
 donors=k['donors']
 assert np.array_equal(donors,np.unique(v['recipient']))
 kernel=k['conditional'].astype('f')/k['scale'][None,:]**.53
 trad=k['traditional'].astype('f')
 scale=np.linalg.norm(trad,axis=0).clip(.1)
 trad=trad/scale[None,:]**.7
 methods=[('residual','corrected',kernel),('positive','corrected',trad)]
 if arm=='participants':methods.append(('decoy','decoy',kernel))
 store={}
 for method,signal,weights in methods:
  key=arm+'_'+method;idx=short[signal];s=short[signal+'_score']
  n=len(idx);store[key]=blank(name,key,n);depth=store[key]['top'].shape[1];t=time.time()
  for j in range(0,n,384):
   sl=slice(j,j+384);u=idx[sl,:36];z=s[sl,:36]
   x=np.zeros((len(u),len(donors)),'f')
   x[np.arange(len(u))[:,None],u]=(z/z[:,:1].clip(.01))**3.25
   # Score all reviewed proteins. Only named assay-supported rows
   # are excluded from the second, diagnostic unsupported slate.
   f=x@weights
   take,raw=compact(f,depth)
   f[:,known]=-np.inf;held,hraw=compact(f,depth)
   record(store[key],sl,take,raw,held,hraw)
   if j%15360==0:stamp(name,key,j,n,round(time.time()-t,2))
 return store
def run(name,arm):
 assert SCOPE=='publication' and (name,arm)in tuple(tasks())
 tag='human_structure_'+name+'_'+arm
 if (J/(tag+'.json')).is_file():verified(tag);return
 v=library();known=active_bank();start=time.time()
 root=O/'structure23'/name;files=[]
 if arm=='direct':
  b=admitted('background')
  store,common,short=raw_scores(name,v,b,registered(name),known)
  f=root/'activation.npz';save(f,**short,**common,bank=BANK);files.append(f)
 else:
  rec=verified('human_structure_'+name+'_direct',False)
  f=root/'activation.npz'
  assert sha(f)==rec['files'][f.relative_to(R).as_posix()]
  short=read(f);assert str(short['bank'])==BANK
  common={k:short[k]for k in ('omitted','nearest')}
  store=propagate(name,arm,v,admitted(arm),known,short)
 for key,arrays in store.items():
  n=PANELS_LATE[name][1]
  for label in ('top','unsupported'):
   top=arrays[label]
   assert len(top)==n and np.all(top>=0)and np.all(top<len(known))and (np.diff(np.sort(top,axis=1),axis=1)>0).all()
   if label=='unsupported':assert not known[top].any()
  for label in ('values','extra_values'):assert np.isfinite(arrays[label]).all()
  f=root/(key+'.npz')
  save(f,**arrays,**common,method=key,registry=v['axis_sha256'],query=PANELS_LATE[name][0],bank=BANK)
  files.append(f)
 done(tag,files,methods=list(store),structure=BANK,query=PANELS_LATE[name][0],common=PRESENCE,
   seconds=time.time()-start,removed_queries=int((common['omitted']>0).sum()))
if __name__=='__main__':
 import torch
 torch.set_num_threads(TH)
 with threadpool_limits(limits=TH,user_api='blas'):run(*tuple(tasks())[SLOT-1])

