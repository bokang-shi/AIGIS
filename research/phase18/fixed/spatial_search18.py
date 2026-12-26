"""Exact historical cosine search and support-adjusted dual-sign witnesses.

A common historical roster is used for every treatment. Duplicate historical
aliases share one averaged representation. If both signs have been observed
for an alias and receptor, that contradictory cell votes for neither sign.
This is a response convention for the experiment, not an inactivity label.
"""
from spatial_basis18 import *
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
import uuid
LIB=HERE/'spatial_search18.cpp'
D18=(RUN/'inputs/fixed'if ON_CX3 else OUT/'direction')/'direction18.npz'
PIN='e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'
NAMES=('maximum','top_three','density','tail')
CUES=('peak','width','mass','effective')
STRATEGIES=('maximum','density','balanced','specific')
NN=128
DEPTH=64
STEP=104
def executable():
 compiler=os.environ.get('CXX')or shutil.which('g++')
 if not compiler and os.name=='nt':compiler=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 if not compiler:raise RuntimeError('compiler required')
 version=subprocess.run([compiler,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
 key=hashlib.sha256((version+sha(LIB)).encode()).hexdigest()[:18]
 folder=CACHE/'native'/key;folder.mkdir(exist_ok=True,parents=True)
 target=folder/('witness.dll'if os.name=='nt'else'witness.so')
 if not target.exists():
  tmp=target.with_name(uuid.uuid4().hex+'_'+target.name)
  flags=['-O3','-std=c++17','-fopenmp','-ffp-contract=off','-shared','-static'if os.name=='nt'else'-fPIC']
  env=os.environ.copy();env.update(TMPDIR=str(folder),TEMP=str(folder),TMP=str(folder))
  env['PATH']=str(Path(compiler).parent)+os.pathsep+env['PATH']
  subprocess.run([compiler,*flags,str(LIB),'-o',str(tmp)],check=True,env=env)
  tmp.replace(target)
 lib=ct.CDLL(str(target))
 f=lib.spatial_search
 f.argtypes=[ct.c_int]*4+[ct.c_void_p]*9;f.restype=ct.c_int
 return f,dict(source=sha(LIB),library=sha(target),compiler=version)
def links(lig,target,sign,group,eligible,n):
 # lig values are original C/P indices relative to the signed source.
 # Choose only the eligible geometry shared by all six treatments.
 lookup=np.full(len(group),-1,'i4')
 lookup[n]=group[n]
 keep=eligible[target]&(lookup[lig]>=0)
 token=lookup[lig[keep]].astype('i8')*TGT+target[keep]
 code,pos=np.unique(token,return_inverse=True);pos=pos.ravel()
 value=np.zeros(len(code),'u1')
 np.bitwise_or.at(value,pos,1<<sign[keep].astype('u1'))
 single=value!=3
 assert np.all((value>=1)&(value<=3))
 identity,protein=np.divmod(code[single],TGT)
 group_rows,index=np.unique(identity,return_inverse=True);index=index.ravel()
 count=np.bincount(index)
 observed=protein+(value[single]==1).astype('i8')*TGT
 receivers,inverse,support=np.unique(observed,return_inverse=True,return_counts=True);inverse=inverse.ravel()
 ptr=np.r_[0,np.cumsum(count)]
 assert count.min()>0 and np.all(np.diff(identity)>=0)
 payload=dict(indptr=ptr.astype('i4'),channels=inverse.astype('i4'),prior=count.astype('f')**(-.38),support=support.astype('i4'))
 info=dict(accepted=int(keep.sum()),distinct=len(code),conflicts=int((~single).sum()),weak=int((value==1).sum()),
    active=int((value==2).sum()),eligible_identities=len(group_rows),profiles=len(n),channels=len(receivers))
 return group_rows.astype('i4'),receivers.astype('i4'),payload,info
def connection(z):
 assert sha(D18)==PIN and sha(FILES/'series_wide.npz')==SOURCES['series_wide.npz']
 d=read(D18,'assay_lig','assay_t','assay_y','eligible')
 raw=read(FILES/'series_wide.npz','broad_index')['broad_index']
 cp=np.searchsorted(raw,d['assay_lig'])
 np.testing.assert_array_equal(raw[cp],d['assay_lig'])
 assert len(cp)==850278 and len(raw)==H
 eligible=d['eligible']
 assert eligible.sum()==2117 and np.isin(d['assay_y'],[0,1]).all()
 training=z['ids'][z['ids']<H]
 data=links(cp,d['assay_t'],d['assay_y'],z['historical_groups'],eligible,training)
 return (*data,eligible)
def decode(z,ref,name):
 ids=z['ids'];train=ids[ids<H]
 status=z['historical_groups'][train]
 available=np.isin(status,ref)
 r=np.searchsorted(ref,status[available]);p=np.nonzero(available)[0]
 assert np.all(ref[r]==status[available])
 assert len(r)==len(p)and np.bincount(r).min()>=1
 c=csr_matrix((np.ones(len(r),'f'),(r,p)),shape=(len(ref),len(train)))
 data=np.load(VECTORS[name],mmap_mode='r')
 assert data.shape==(len(ids),C)
 history=standard(c@data[:len(train)].astype('f'))
 query=standard(data[len(train):].astype('f'))
 assert np.isfinite(history).all()and np.isfinite(query).all()
 np.testing.assert_allclose((history*history).sum(1),1.,atol=1.e-5)
 # Quantize the renormalized coordinates to a 2^-19 grid. Their products
 # and 256-term sums are exact in FP64, regardless of query batching.
 def exact(v):
  return np.ascontiguousarray(np.rint(v.astype('d')*524288.)/524288.)
 return exact(history),exact(query)
def resolve(f,x,op):
 b,n=x.shape
 keys=['indptr','channels','prior','support']
 args=[op[key]for key in keys]
 channels=len(op['support'])
 assert all(a.flags.c_contiguous for a in [x,*args])
 assert [a.dtype for a in [x,*args]]==[np.float32,np.int32,np.int32,np.float32,np.int32]
 assert op['indptr'].shape==(n+1,)and op['prior'].shape==(n,)and op['indptr'][-1]==len(op['channels'])
 assert op['channels'].min()>=0 and op['channels'].max()<channels
 values=np.empty((b,channels,len(NAMES)),'f');ids=np.empty((b,NN),'i4')
 near=np.empty((b,NN),'f');summary=np.empty((b,len(CUES)),'f')
 rc=f(b,n,channels,THREADS,*(v.ctypes.data for v in (x,*args,values,ids,near,summary)))
 assert not rc and np.isfinite(values).all()and np.isfinite(summary).all()
 assert np.all((ids>=0)&(ids<n))and np.all(np.diff(near,axis=1)<=0)
 assert np.all(values[:,:,1]<=values[:,:,0]+1.e-6)and np.all(values[:,:,2:]>=0.)
 np.testing.assert_array_equal(take(x,ids),near)
 return values,ids,near,summary
def manual(x,op,val,ids,near,context):
 size=len(x);idx=np.argsort(-x,kind='stable')[:NN]
 np.testing.assert_array_equal(ids,idx);np.testing.assert_array_equal(near,x[idx])
 peak=near[0];w=np.float32(np.clip(peak-near[31],.052,.24))
 s=np.exp((x-peak)*np.float32(np.float32(2.4)/w))
 total=s.astype('d').sum();neff=total*total/(s.astype('d')**2).sum()
 np.testing.assert_allclose([peak,w,total,neff],context,atol=1.e-6,rtol=5.e-6)
 bins=np.clip(((x+1.)*2048).astype('i4'),0,4095)
 frequency=np.bincount(bins,minlength=4096)[::-1].cumsum()[::-1]
 index=np.repeat(np.arange(size),np.diff(op['indptr']))
 order=np.argsort(op['channels'],kind='stable')
 blocks=np.r_[0,op['support'].cumsum()]
 witness=[]
 for j,count in enumerate(op['support']):
  addresses=index[order[blocks[j]:blocks[j+1]]]
  v=np.sort(x[addresses].astype('d'))[::-1]
  density=np.sum(s[addresses].astype('d')*op['prior'][addresses])
  prob=(frequency[bins[addresses].max()]+.5)/(size+1)
  chance=-np.log(-np.expm1(count*np.log1p(-prob)))
  witness.append((v[0],v[:3].mean(),np.log1p(1000.*density/total),chance))
 np.testing.assert_allclose(np.asarray(witness),val,atol=1.e-6,rtol=1.e-5)
def scores(v,receivers,cue):
 pos=receivers<TGT;target=receivers[pos]
 yes=v[:,pos];other=receivers[~pos]-TGT
 k=np.searchsorted(other,target).clip(max=len(other)-1)
 seen=target==other[k]
 no=v[:,~pos][:,k]
 best,runner,pressure,tails=np.moveaxis(yes,-1,0)
 strength=(.76*best+.24*runner)
 discount=np.where(seen,np.logaddexp(0.,(no[:,:,0]-best)/cue[:,1:2]*3.),0.)
 value=3.*(strength-cue[:,:1])/cue[:,1:2]
 mixture=.68*value+.22*pressure+.10*tails
 return target,dict(maximum=best,density=pressure,balanced=mixture-.41*discount,specific=.52*value+.48*tails)
def orders(v,receivers,cue):
 target,points=scores(v,receivers,cue)
 # The strongest supported witnesses can nominate a target independently
 # of the incumbent. There are no artificial weak scores at unobserved cells.
 indices=[];values=[]
 for key in STRATEGIES:
  x=points[key]
  pos=np.argsort(-x,axis=1,kind='stable')[:,:DEPTH]
  indices.append(target[pos]);values.append(take(x,pos))
 return np.stack(indices,axis=1).astype('i2'),np.stack(values,axis=1).astype('f')
def artifacts(name):
 return FULL/f'witness_{name}.npz',CACHE/f'witness_{name}.npy',FULL/f'rank_{name}.npz'
def similarity(q,d):
 sim=q@d.T
 # Stable finite resolution before accumulating empirical tail probabilities.
 sim*=131072.;np.rint(sim,out=sim);sim/=131072.
 return np.ascontiguousarray(sim,dtype='f')
def run_search(slot):
 assert ON_CX3 and slot in range(len(KEYS))
 t=time.time();name=KEYS[slot]
 z,parent=verify_basis(name);f,compiled=executable()
 reference,receivers,op,counts,eligible=connection(z)
 d,q=decode(z,reference,name)
 restored=z['ids'][z['ids']>=H]-H
 assert len(q)==len(restored)
 packet,matrix,compact=artifacts(name)
 config=dict(source=parent,worker=sha(Path(__file__)),candidate=name,compiled=compiled,training=PIN,
    groups=digest(reference),query=digest(restored),membership=digest(receivers),
    historical=counts,columns=NAMES,context=CUES,strategies=STRATEGIES)
 signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
 dest=matrix.with_suffix('.new.npy')
 shape=(len(q),len(receivers),len(NAMES))
 storage=np.lib.format.open_memmap(dest,mode='w+',dtype='f2',shape=shape)
 log('start matched witness',name,len(q),len(d),counts)
 samples=np.asarray([0,len(q)-1,len(q)//2])
 trial=similarity(q[samples],d)
 direct=resolve(f,trial,op)
 for i in range(len(trial)):manual(trial[i],op,*(v[i]for v in direct))
 log('scalar check',name,time.time()-t)
 groups={};items={}
 for start in range(0,len(q),STEP):
  sl=slice(start,min(start+STEP,len(q)))
  x=similarity(q[sl],d)
  labels0,ind,sim,ctx=resolve(f,x,op)
  del x
  top,value=orders(labels0,receivers,ctx)
  storage[sl]=labels0
  for k,v in dict(ids=ind,similarity=sim,context=ctx,top=top,scores=value).items():groups.setdefault(k,[]).append(v)
  if start%(STEP*20)==0:log('witnesses',sl.stop,round(time.time()-t,1))
 storage.flush()
 items={k:np.concatenate(v)for k,v in groups.items()}
 check=storage[samples].astype('f')
 np.testing.assert_allclose(direct[0],check,rtol=.001,atol=3.e-5)
 np.testing.assert_array_equal(direct[1],items['ids'][samples])
 np.testing.assert_array_equal(direct[2],items['similarity'][samples])
 np.testing.assert_array_equal(direct[0].astype('f2'),storage[samples])
 del storage
 dest.replace(matrix)
 validate(items['top'].reshape(-1,DEPTH),eligible)
 compressed(packet,**items,groups=reference,query=restored,support=op['support'],receivers=receivers,eligible=eligible)
 compressed(compact,query=restored,top=items['top'][:,:,:10],scores=items['scores'][:,:,:10],
    context=items['context'],strategy=np.asarray(STRATEGIES))
 done('spatial_search_'+name,[packet,compact],config=config,signature=signature,matrix=sha(matrix),shape=shape,
   seconds=time.time()-t,held_labels=0,original_only=True)
 log('sealed receptor-conditioned evidence',name,time.time()-t)
def test_search():
 assert not ON_CX3
 f,compiled=executable()
 z=read(FILES/'series_wide.npz','identity_group')
 identity=z['identity_group']
 valid=np.random.default_rng(771675).choice(H,45000,replace=False)
 valid=np.sort(valid)
 ref,rec,op,spec,eligible=connection(dict(ids=valid,historical_groups=identity))
 rng=np.random.default_rng(31789)
 d=standard(rng.normal(size=(len(ref),C)).astype('d'));q=standard(rng.normal(size=(41,C)).astype('d'))
 d=np.rint(d*524288.)/524288.;q=np.rint(q*524288.)/524288.
 whole=similarity(q,d)
 np.testing.assert_array_equal(similarity(q[[0,7,4,0]],d),whole[[0,7,4,0]])
 np.testing.assert_array_equal(similarity(q[:1],d),whole[:1])
 x=rng.normal(size=(8,len(ref))).astype('f')*.12
 x[2]=0.;x[1,:3]=.79
 out=resolve(f,x,op)
 for j in range(4):manual(x[j],op,*(v[j]for v in out))
 top,scores0=orders(out[0],rec,out[3]);validate(top.reshape(-1,DEPTH),eligible)
 c=np.r_[2,1,7,1,4]
 changed=resolve(f,x[c],op)
 for a,b in zip(out,changed):np.testing.assert_array_equal(a[c],b)
 print('signed witness checks',spec,compiled)
if __name__=='__main__':
 with threadpool_limits(limits=THREADS):test_search()if '--fixture'in sys.argv else run_search(SLOT-1)
