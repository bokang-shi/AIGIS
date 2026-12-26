"""Cross-fitted transport of historical forecast residuals by molecular GP.

For each pair (outer, recipient) fit exclusively on the remaining groups.
All priors are historical forecasts. Neither labels nor fitted ranks of any
excluded fold act as priors. A zero indicates the absence of a report.
"""
from residual_bank18 import *
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse import csr_matrix
PIN='e0867f0ad36ee808780888d12474496572fc07c7deb2ecdb944d88f04da6ef0a'
SLATES=(FIXED if ON_CX3 else B/'breadth/concordance')/'ligand_projection.npz'
HOLD=72
WIDTH=96
MODELS0=('vote','gaussian','conditioned')
OUTPUTS=('prior',*[m+'_'+c for m in MODELS0 for c in ('raw','assigned','residual')])
FIELDS=('expected_active','expected_weak','reported_active','reported_weak','assigned_active','assigned_weak')
SUPPORT=('peak','leverage','noise','absolute','effective','negative','distinct')
RNG=613903
NOISE=.26
def note(k):return REPORT/f'residual_fit_{k}.json'
def packet(k):return HOME/f'transport_{k}.npz'
def directory(k):return STORE/f'outer{k}'
def area(k):return SCRATCH/f'outer{k}'
def stamp(cfg):return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
def retrieve():
 cert=json.loads(TRACE.read_text())
 assert cert['source']==sha(HERE/'residual_bank18.py')and cert['inputs']==PINS
 assert cert['ancestor']==INITIAL and cert['omitted_language']==list(MISSING)
 assert cert['kernel']=='masked_direct_sum_unit_diagonal_v2'
 assert cert['development_labels']==0 and cert['priors']==list(RULES)and cert['nominations']==K
 assert cert['files'][BASE.name]==sha(BASE)and sha(LATER)==PINS[LATER.name]and sha(SLATES)==PIN
 d=read(BASE);e=read(SLATES,'packed','reverse','eligible')
 for key,value in [('ok','eligible'),('fold','fold'),('groups','groups')]:
  np.testing.assert_array_equal(d[key],e[value]if key=='ok'else read(LATER,value)[value])
 assert d['allowed'].sum()==cert['ready']and d['ok'].sum()==2117
 assert np.array_equal(d['allowed'],d['history_allowed']&~d['different_folds'])
 assert np.unique(np.column_stack((d['fold'],d['groups'])),axis=0).shape[0]==len(np.unique(d['groups']))
 v=d['allowed'];assert len(np.unique(np.column_stack((d['fold'][v],d['chemistry'][v])),axis=0))==len(np.unique(d['chemistry'][v]))
 return d,e,cert
def coordinates(d,e,k):
 rev=e['reverse'][:,k];positions=np.where(rev>=0,take(e['packed'],rev),-1).astype('i2')
 validate(positions,d['ok'],pad=True)
 return positions
def load_kernel(cert):
 out=[]
 for name in CHANNELS:
  f=path(name);assert sha(f)==cert['values'][name]['source']
  z=np.load(f,mmap_mode='r');assert z.shape==(N,N)and z.dtype==np.float32
  out.append(z)
 return out
def partition(d,k,g):
 held=d['fold']==k
 q=np.flatnonzero((d['fold']==g)&d['allowed'])
 tr=np.flatnonzero(d['allowed']&~held&(d['fold']!=g))
 assert len(tr)>0 and not np.intersect1d(q,tr).size
 for key in ('groups','chemistry'):
  assert not np.intersect1d(d[key][tr],d[key][q]).size
  assert not np.intersect1d(d[key][tr],d[key][held]).size
 assert not np.any(np.isin(d['fold'][tr],[k,g]))
 return tr,q
def observation(tr,d,k,g):
 n=len(d['fold']);approved=np.zeros(n,bool);approved[tr]=True
 assert not np.any(approved&((d['fold']==k)|(d['fold']==g)|~d['allowed']))
 lookup=np.full(n,-1,'i4');lookup[tr]=np.arange(len(tr))
 labels=np.zeros((len(tr),TGT,2),'i1')
 for col,name in enumerate(('pos','neg')):
  addresses=read(LATER,name)[name]
  code=addresses[approved[addresses//TGT]].astype('i8')
  source,target=np.divmod(code,TGT)
  assert approved[source].all()and np.all(lookup[source]>=0)
  assert np.all(d['ok'][target])
  labels[lookup[source],target,col]=1
  assert len(code)==labels[:,:,col].sum()
 assert labels.sum(2).max()==1
 # No measured eligible interaction provides neither signs nor useful
 # exposure evidence, so these rows are omitted from the fitting bank.
 fit=labels.sum((1,2))>0
 return tr[fit],labels[fit]
def mass(d,tr,eligible):
 a=d['roster'][tr];p=d['forecasts'][tr]
 out=np.zeros((len(a),len(eligible),2),'f')
 q,j=np.where(a>=0);out[q,a[q,j]]=p[q,j]
 assert not out[:,~eligible].any()
 return out
def exchange(y,p,seed):
 # Shuffle intact residual vectors within reporting burden, measured
 # sign and historical confidence strata. Never use receiver labels.
 rng=np.random.default_rng(seed)
 counts=y.sum(1)
 a=np.minimum(counts[:,0],4);b=np.minimum(counts[:,1],4)
 peak=p[:,:,0].max(1)
 conf=np.searchsorted([.05,.15,.35,.65,.85],peak)
 frame=(a*5+b)*6+conf
 pi=np.arange(len(y))
 for key in np.unique(frame):
  block=np.flatnonzero(frame==key)
  if len(block)>1:
   ix=rng.permutation(block)
   pi[ix]=np.roll(ix,1)
 assert np.array_equal(np.sort(pi),np.arange(len(y)))and np.array_equal(frame,frame[pi])
 return pi,dict(moved=int(np.sum(pi!=np.arange(len(pi)))),strata=len(np.unique(frame)),permutation=digest(pi.astype('i8')))
def factor(x,kernels,condition):
 i,j=x
 a=kernels[0][np.ix_(i,j)].astype('d')
 if condition:a*=.25+.75*kernels[1][np.ix_(i,j)].astype('d')
 return a
def groups(d,tr):
 def sizes(key):
  f,ind,n=np.unique(d[key][tr],return_inverse=True,return_counts=True)
  return n[ind.ravel()].astype('d')
 repeats=sizes('chemistry');volume=sizes('groups')
 return repeats*np.power(np.maximum(volume/repeats,1.),.16)
def weights(d,tr,q,kernels,method):
 t=time.time();burden=groups(d,tr)
 conditional=method=='conditioned'
 cross=factor((q,tr),kernels,conditional)
 if method=='vote':
  w=np.exp(22.*(cross-cross.max(1,keepdims=True)))/burden
  w/=w.sum(1,keepdims=True)
  check=None;error=0.
 else:
  Kdd=factor((tr,tr),kernels,conditional)
  n=len(tr)
  assert np.max(np.abs(np.diag(Kdd)-1.))<1.e-4
  Kdd.flat[::n+1]+=NOISE*burden
  fac=cho_factor(Kdd.T,lower=True,overwrite_a=True,check_finite=False)
  w=cho_solve(fac,cross.T,overwrite_b=False,check_finite=False).T
  probe=np.array([0,len(tr)//3,7,len(tr)-1])
  ref=factor((tr[probe],tr),kernels,conditional)
  ref[np.arange(len(probe)),probe]+=NOISE*burden[probe]
  error=float(np.max(np.abs(ref@w.T-cross[:,probe].T)))
  repeated=cho_solve(fac,cross[-1],check_finite=False)
  assert np.max(np.abs(repeated-w[-1]))<1.e-9 and error<1.e-7,error
  check=digest(np.diag(fac[0]))
  del Kdd,fac
 assert np.isfinite(w).all()
 total=np.abs(w).sum(1);v=np.einsum('ij,ij->i',w,cross)
 norm0=np.einsum('ij,ij->i',w,w)
 if method!='vote':assert v.max()<=1.+1.e-5 and v.min()>=-1.e-7
 context=np.column_stack([cross.max(1),v,np.sqrt(norm0),total,total**2/norm0,np.minimum(w,0.).sum(1),
      np.einsum('ij,ij->i',w,w/np.sqrt(burden))]).astype('f')
 assert np.isfinite(context).all()
 return w.astype('f'),context,dict(diag=check,error=error,noise=NOISE if method!='vote'else 0.,mass=digest(burden),
      seconds=time.time()-t,mean_leverage=float(v.mean()),max_leverage=float(v.max()))
def maps(w,y,p,perm):
 # Multiply reported events sparsely. Expected exposures are dense BLAS
 # panels and use exactly the same weights as the events.
 n=len(w);d=len(perm);m=y.shape[1]
 yr=csr_matrix(y.reshape(d,-1).astype('f'))
 p=p.reshape(d,-1)
 observed=(yr.T@np.ascontiguousarray(w.T)).T
 expected=w@p
 random=w[:,np.argsort(perm)]
 swapped=(yr.T@np.ascontiguousarray(random.T)).T-random@p
 out=np.concatenate([x.reshape(n,m,2)for x in (expected,observed,swapped)],axis=2)
 # Independently multiply a small subset in double precision. Selected
 # columns include targets with prior mass and at least one nonzero label.
 i=np.array([0,n//2,n-1]);j=np.union1d(np.flatnonzero(y.reshape(d,-1).any(0))[:5],np.argmax(p[:5],axis=1))
 tr=y.reshape(d,-1)[:,j].astype('d')
 base=p[:,j].astype('d');local=w[i].astype('d')
 loc=(local@base,local@tr,local@(tr-base)[perm])
 for k,z in enumerate(loc):
  np.testing.assert_allclose(out[i,:,2*k:2*k+2].reshape(len(i),-1)[:,j],z,atol=3.e-5,rtol=3.e-5)
 return out
def arms(a,b):
 yield 'prior',a
 for j,key in enumerate(MODELS0):
  z=b[:,:,j]
  yield key+'_raw',z[:,:,2:4]
  yield key+'_assigned',a+z[:,:,4:6]
  yield key+'_residual',a+(z[:,:,2:4]-z[:,:,:2])
def direct(a,b):
 # Risk-adjusted scores use a shared scale for each arm. Keep real-valued
 # regression predictions. They are utilities rather than probabilities.
 ranks=[]
 for key,value in arms(a,b):
  r=value[:,:,0];weak=value[:,:,1]
  ranks.append(np.stack((r,r-.36*weak),axis=2))
 return np.stack(ranks,axis=2)
def select(native,ids,prior,evidence):
 n=len(native);m=len(ids)
 ix=np.full(TGT,-1,'i2');ix[ids]=np.arange(m)
 view=np.empty((n,HOLD+WIDTH),'i2');view[:,:HOLD]=native
 q,j=np.where(native>=0);q0=np.arange(n)[:,None];col=ix[native[q,j]]
 assert np.all(col>=0)
 # None of the extra slots is chosen by the native retrieval rank or
 # the outcomes. Remove only already nominated identities.
 scores=direct(prior,evidence)
 assert np.isfinite(scores).all()
 seen=np.zeros((n,m),bool);seen[q,col]=True
 ranks=np.empty((n,len(OUTPUTS),2,10),'i2')
 for v in range(len(OUTPUTS)):
  for kind in range(2):
   j=np.argsort(-scores[:,:,v,kind],axis=1,kind='stable')[:,:10]
   ranks[:,v,kind]=ids[j]
 for j,tag in enumerate(('prior','conditioned_residual','gaussian_raw','vote_raw')):
  s=scores[:,:,OUTPUTS.index(tag),1]
  eligible=~seen&(s>0.)
  best=np.argsort(-np.where(eligible,s,-np.inf),axis=1,kind='stable')[:,:24]
  valid=eligible[q0,best]
  view[:,HOLD+j*24:HOLD+(j+1)*24]=np.where(valid,ids[best],-1)
  seen[q0,best]|=valid
 valid=view>=0;index=ix[view[valid]]
 assert (index>=0).all()
 a=np.zeros((*view.shape,2),'f');b=np.zeros((*view.shape,len(MODELS0),len(FIELDS)),'f')
 q=np.where(valid)[0];a[valid]=prior[q,index];b[valid]=evidence[q,index]
 return dict(ids=view,direct=ranks,prior=a,transport=b),scores
def step(d,x,k,g,tr,q,y,native,*,full=None):
 ix=np.flatnonzero(d['ok']);start=time.time()
 prior=mass(d,tr,d['ok'])[:,ix];target=mass(d,q,d['ok'])[:,ix]
 y=y[:,ix];perm,diagnosis=exchange(y,prior,RNG+7*k+g)
 info=dict(outer=k,receiver=g,donors=len(tr),recipients=len(q),permutation=diagnosis,fit=digest(tr.astype('i8')),
    groups=digest(np.unique(d['groups'][tr]).astype('i8')),patterns=digest(np.unique(d['chemistry'][tr]).astype('i8')),
    truth=digest(y),active=int(y[:,:,0].sum()),weak=int(y[:,:,1].sum()),receptors=len(ix),history=digest(prior),
    query=digest(q.astype('i8')),regression={},query_history=digest(target))
 evidence=np.empty((len(q),len(ix),len(MODELS0),len(FIELDS)),'f')
 context=np.empty((len(q),len(MODELS0),len(SUPPORT)),'f')
 for j,key in enumerate(MODELS0):
  w,diagnostics,trace=weights(d,tr,q,x,key)
  info['regression'][key]=trace
  evidence[:,:,j]=maps(w,y,prior,perm)
  context[:,j]=diagnostics
  del w;gc.collect()
  log('estimated',k,g,key,len(tr),len(q),round(time.time()-start,2))
 counts=y.sum(0);control=prior.sum(0,dtype='d')
 lookup=np.zeros((TGT,4),'f')
 lookup[ix]=np.column_stack([counts,control])
 output=[];checksum=None
 if full is not None:
  full.parent.mkdir(exist_ok=True,parents=True)
  cube=np.lib.format.open_memmap(full,mode='w+',dtype='f',shape=(len(q),len(ix),len(OUTPUTS),2))
 for i in range(0,len(q),384):
  s=slice(i,i+384);page,forecast=select(native[q[s]],ix,target[s],evidence[s])
  page['support']=np.where(page['ids'][:,:,None]>=0,lookup[page['ids']],0.)
  if full is not None:cube[s]=forecast
  output.append(page)
 if full is not None:
  cube.flush();del cube
  checksum=sha(full)
 z={name:np.concatenate([a[name]for a in output])for name in output[0]}
 z['context']=context;z['query']=q.astype('i4')
 validate(z['ids'],d['ok'],pad=True)
 validate(z['direct'].reshape(-1,10),d['ok'])
 info.update(elapsed=time.time()-start,coefficients=digest(evidence),responses=checksum)
 return z,info
def config(k,native,cert):
 return dict(outer=k,code={n:sha(HERE/(n+'.py'))for n in ('residual_bank18','residual_fit18','bench','series_paths18')},
    history=sha(TRACE),slate=PIN,addresses=digest(native),inputs=PINS,methods=list(MODELS0),roles=list(OUTPUTS),
    rng=RNG,nugget=NOISE,blocked=cert['outer'][str(k)],held_labels=0)
def run(k):
 assert ON_CX3 and 0<=k<4
 d,e,cert=retrieve();native=coordinates(d,e,k)
 cfg=config(k,native,cert);sig=stamp(cfg)
 t=time.time();pieces={};summary={};loaded=0
 folder=area(k)/sig[:24];folder.mkdir(exist_ok=True,parents=True)
 files=[];x=load_kernel(cert)
 for g in [k,*[j for j in range(4)if j!=k]]:
  tr,q=partition(d,k,g);count=len(tr)
  assert count==cfg['blocked'][g]
  tr,y=observation(tr,d,k,g)
  out=folder/f'hold_{g}.npz';record=folder/f'hold_{g}.json'
  forecasts=area(k)/'scores.npy'if g==k else None
  cached=json.loads(record.read_text())if record.exists()else{}
  if (cached.get('signature')==sig and out.exists()and sha(out)==cached['packet'] and
        (g!=k or(forecasts.exists()and cached['log']['responses']==sha(forecasts)))):
   piece=read(out);trace=cached['log'];loaded+=1
   assert trace['fit']==digest(tr.astype('i8'))and trace['truth']==digest(y[:,d['ok']])
   np.testing.assert_array_equal(piece['query'],q)
  else:
   piece,trace=step(d,x,k,g,tr,q,y,native,full=forecasts)
   trace['without_measurements']=count-len(tr)
   put(out,**piece);jwrite(record,dict(signature=sig,packet=sha(out),log=trace))
  summary[str(g)]=trace
  # Exact training identities are saved separately from predictions.
  spec=compressed(directory(k)/f'donors_{g}.npz',fold=np.array([k,g]),donor=tr.astype('i4'),
    event=np.flatnonzero(y).astype('i4'),recipient=q.astype('i4'),receptor=np.flatnonzero(d['ok']).astype('i2'))
  files.append(spec);pieces[g]=piece;gc.collect()
 keys=set(pieces[0]);rows=np.concatenate([p['query']for p in pieces.values()])
 np.testing.assert_array_equal(np.sort(rows),np.flatnonzero(d['allowed']))
 final={}
 for name in sorted(keys-{'query'}):
  sample=pieces[0][name];v=np.zeros((N,*sample.shape[1:]),sample.dtype)
  if name in ('ids','direct'):v.fill(-1)
  for p in pieces.values():v[p['query']]=p[name]
  final[name]=v
 final['ids'][:,:HOLD]=native
 final['present']=d['allowed']
 validate(final['ids'],d['ok'],pad=True)
 f=compressed(packet(k),names=np.array(OUTPUTS),methods=np.array(MODELS0),fields=np.array(FIELDS),signals=np.array(SUPPORT),**final)
 done(note(k).stem,[f,*files],configuration=cfg,signature=sig,resumed=loaded,panels=summary,seconds=time.time()-t,
     note='Matched historical forecasts. Donor partitions exclude outer and recipient folds throughout. No receiver outcomes. Signed regression estimates report probability, not latent binding.')
 log('completed residual fold',k,round(time.time()-t,2))

def fixture():
 import tempfile
 t=time.time();provenance()
 d=read(LATER,'fold','groups','ok');a=read(SLATES,'packed','eligible','reverse')
 assert sha(SLATES)==PIN
 d['chemistry']=np.arange(N);d['allowed']=np.arange(N)%131!=0
 k=0
 positions=coordinates(d,a,k)
 rng=np.random.default_rng(21587);c=np.flatnonzero(d['ok'])
 d['roster']=c[(np.arange(N)[:,None]*19+np.arange(K)[None,:]*29)%len(c)]
 d['forecasts']=rng.exponential(.01,(N,K,2)).astype('f')
 for g in (0,1):
  origins,targets=partition(d,k,g);train,y=observation(origins,d,k,g)
  tr=train[:311];q=targets[:173];n=len(tr)+len(q)
  ix=np.r_[tr,q]
  small={}
  for key in ('ok',):small[key]=d[key]
  for key in ('roster','forecasts','groups','chemistry'):small[key]=d[key][ix]
  small['chemistry'][3]=small['chemistry'][2]
  keep=np.arange(len(tr));te=np.arange(len(tr),n)
  xt=[norm(rng.normal(size=(n,110)))for _ in CHANNELS]
  kernels=[.5+.5*(z@z.T)for z in xt]
  with tempfile.TemporaryDirectory(dir=B)as folder:
   full=Path(folder)/'probe.npy'
   p,r=step(small,kernels,k,g,keep,te,y[:len(tr)],positions[ix],full=full)
   assert r['responses']==sha(full)
   np.testing.assert_array_equal(p['ids'][:,:HOLD],positions[q])
   old=np.load(full,mmap_mode='r');assert old.shape==(len(te),2117,len(OUTPUTS),2)
   probe=np.array([12,6,0,9,12])
   fresh,r1=step(small,kernels,k,g,keep,te[probe],y[:len(tr)],positions[ix])
   for key in ('ids','prior','transport','context','direct','support'):
    if p[key].dtype.kind=='f':np.testing.assert_allclose(p[key][probe],fresh[key],atol=2.e-6,rtol=1.e-5)
    else:np.testing.assert_array_equal(p[key][probe],fresh[key])
   for i,tag in enumerate(OUTPUTS):
    for j in range(2):
     expected=c[np.argsort(-old[:, :, i,j],axis=1,kind='stable')[:,:10]]
     np.testing.assert_array_equal(p['direct'][:,i,j],expected)
   del old
  print('GP checked',k,g,len(origins),len(train),r['permutation']['moved'])
 log('completed GP smoke',time.time()-t)
if __name__=='__main__':
 cli=argparse.ArgumentParser();cli.add_argument('--fixture',action='store_true');cmd=cli.parse_args()
 with threadpool_limits(limits=THREADS):fixture()if cmd.fixture else run(SLOT-1)

