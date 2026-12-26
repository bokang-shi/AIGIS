"""Full 2,117-way chemistry readout and independent proposals for expansion.

No labels are loaded by this process. Every chemistry arm votes on the same
candidate pool. Native rows are mapped through their own fold-specific mask
only at the subsequent grouped fit. No union across folds affects nomination.
"""
from translation_data18 import *
import translation_net18 as net,translation_fit18 as fit
from scipy.special import logsumexp
ADDRESS=(BASE if ON_CX3 else OUT/'breadth/concordance')/'ligand_projection.npz'
APIN='e0867f0ad36ee808780888d12474496572fc07c7deb2ecdb944d88f04da6ef0a'
TRACE=REPORT/'translation_attach.json';ALLCAND=P/'proposals.npz';INDEX=CACHE/'policy.npy'
COMMON=99;EXTEND=128;NATIVE=72;CAP=COMMON+EXTEND
VARIANTS=net.ARMS
ROUTES=net.STATES
EVIDENCE=('union','capture','strict','direct','reported','positive','mixture','weak','signprob','contrast',
          'recall','priority','lead','gap','reported_rank','positive_rank','direct_rank','mixture_rank','disagreement','normalizer')
def verify():
 assert sha(ADDRESS)==APIN
 _,m,q=fit.material(False)
 z=read(ADDRESS,'packed','reverse','eligible');axis=m['axis']
 assert np.array_equal(np.flatnonzero(z['eligible']),axis)
 validate(z['packed'],z['eligible'],pad=True)
 assert z['reverse'].shape==(N,4,NATIVE)and z['packed'].shape==(N,COMMON)
 receipts=[];sources=[]
 for arm in VARIANTS:
  card=fit.meta(arm);r=json.loads(card.read_text());cfg=r['configuration']
  assert cfg==fit.recipe(arm,cfg['device']=='cpu')and r['signature']==fit.config_key(cfg)
  assert r['history'][-1]['epoch']==fit.NSTEP
  assert r['files'][fit.result(arm).name]==sha(fit.result(arm))
  for name,pin in r['models'].items():assert sha(FITS/r['folder']/name)==pin
  x=np.load(fit.result(arm),mmap_mode='r')
  assert x.shape==(N,4,2117)and x.dtype==np.float32
  receipts.append(sha(card));sources.append(x)
 return z,m,sources,receipts
def support(m):
 t=m['target'];c=m['observed'];b=m['broad'];k=len(m['axis'])
 masks=(np.ones(len(c),bool),c>0,c==2,c==1,(b>=2)&(b<4),(b>=4)&(b<6),b==1,(b>0)&(c>0))
 mass=np.stack([np.bincount(t[x],minlength=k)for x in masks],axis=1)
 assert mass[:,0].sum()==len(t)and (mass[:,0]>0).all()
 return mass.astype('i4')
def inverse(order):
 y=np.empty_like(order)
 np.put_along_axis(y,order,np.arange(order.shape[1])[None,:],axis=1)
 return y
def decode(raw,stats):
 u,c,s,d=np.moveaxis(raw,1,0)
 report=u+log_expit(c);active=report+log_expit(s);mixture=.54*active+.46*d
 rank=np.argsort(-np.stack([u,report,active,d,mixture],axis=1),axis=2,kind='stable')
 assert rank.shape[1]==len(ROUTES)
 # Relative transfer trends are expressed on the same target-specific axes.
 rate=np.log((stats[:,2]+2.)/(stats[:,3]+2.))
 posterior=expit(s);weak=report+log_expit(-s)
 ll=logsumexp(report,axis=1,keepdims=True)-logsumexp(u,axis=1,keepdims=True)
 y=mixture.max(axis=1,keepdims=True);cut=np.take_along_axis(mixture,rank[:,4,9:10],axis=1)
 normal=mixture-logsumexp(mixture,axis=1,keepdims=True)
 fields=[u,c,s,d,report,active,mixture,weak,posterior,s-rate,report-logsumexp(report,axis=1,keepdims=True),
   active-logsumexp(active,axis=1,keepdims=True),mixture-y,mixture-cut]
 fields.extend(np.log1p(inverse(rank[:,i]))for i in (1,2,3,4))
 fields.extend([normal-(d-logsumexp(d,axis=1,keepdims=True)),np.broadcast_to(ll,mixture.shape)])
 v=np.stack(fields,axis=2).astype('f')
 assert v.shape==(*u.shape,len(EVIDENCE))and np.isfinite(v).all()
 return v,rank[:,:,:EXTEND]
def proposals(stats,z,axis,layers):
 records=[];orders=[]
 for x in layers:
  vals,idx=decode(x,stats);records.append(vals);orders.append(idx)
 order=np.stack(orders,axis=1)
 n=len(order);width=len(axis)
 assert order.shape==(n,len(VARIANTS),len(ROUTES),EXTEND)
 # Four ordinal votes per arm plus a lower-weight reporting vote.
 quality=np.asarray([.21,.61,1.,1.,1.14])[None,None,:,None]
 weight=np.broadcast_to(quality/(4.+np.arange(EXTEND)),order.shape)
 key=(np.arange(n)[:,None,None,None]*width+order).ravel()
 votes=np.bincount(key,weights=weight.ravel(),minlength=n*width).reshape(n,width)
 proposal=np.argsort(-np.round(votes,10),axis=1,kind='stable')[:,:EXTEND]
 assert (take(votes,proposal)>0).all()
 ids=np.column_stack((z,axis[proposal]))
 reverse=np.full(TGT,-1,'i4');reverse[axis]=np.arange(len(axis))
 local=reverse[ids];valid=ids>=0;assert (local[valid]>=0).all()
 mapped=np.stack([rec[np.arange(n)[:,None],local]for rec in records],axis=2)
 mapped[~valid]=0.
 return axis[proposal],axis[order[:,:,:,:24]],mapped
def build():
 assert ON_CX3
 start=time.time();z,m,sources,receipts=verify();axis=m['axis'];stats=support(m)
 preliminary=[];raw=[];INDEX.parent.mkdir(parents=True,exist_ok=True)
 stage=INDEX.with_name(INDEX.name+'.part.'+str(os.getpid()))
 y=np.lib.format.open_memmap(stage,mode='w+',dtype='f4',shape=(N,CAP,len(VARIANTS),len(EVIDENCE)))
 for lo in range(0,N,256):
  j=slice(lo,min(N,lo+256))
  p,o,features=proposals(stats,z['packed'][j],axis,[r[j]for r in sources])
  preliminary.append(p);raw.append(o);y[j]=features
  if lo==0:
   test=np.array([4,8,1,3,2,0,3])
   repeat=proposals(stats,z['packed'][test],axis,[r[test]for r in sources])
   for a,b in zip((p[test],o[test],features[test]),repeat):np.testing.assert_array_equal(a,b)
   one=proposals(stats,z['packed'][:1],axis,[r[:1]for r in sources])
   for a,b in zip((p[:1],o[:1],features[:1]),one):np.testing.assert_array_equal(a,b)
  if lo%4096==0:log('attached',lo,round(time.time()-start,1))
 y.flush();del y;stage.replace(INDEX)
 recent=np.concatenate(preliminary);validate(recent,z['eligible'])
 paths=compressed(ALLCAND,extra=recent,top=np.concatenate(raw),axis=axis,mass=stats,packed=z['packed'],
    reverse=z['reverse'],arms=np.array(VARIANTS),roles=np.array(ROUTES),columns=np.array(EVIDENCE))
 done('translation_attach',[paths],scope=RELEASE,models=receipts,inputs=sha(RECEIPT),candidate_map=APIN,
   features=sha(INDEX),source=sha(Path(__file__)),held_labels=0,queries=N,catalogue=len(axis),
   nominations=EXTEND,seconds=time.time()-start)
def check():
 rng=np.random.default_rng(93);axis=np.arange(2117,dtype='i2')
 n=17;z=np.full((n,COMMON),-1,'i2');z[:,:55]=np.arange(55)
 stats=rng.integers(0,300,size=(len(axis),8));layers=[rng.normal(size=(n,4,2117)).astype('f')for _ in VARIANTS]
 a=proposals(stats,z,axis,layers)
 t=np.array([0,7,1,2,8,4,1,2]);b=proposals(stats,z[t],axis,[v[t]for v in layers])
 for d,e in zip(a,b):np.testing.assert_array_equal(d[t],e)
 for j,x in enumerate(layers):
  score=net.diagnostics(net.torch.from_numpy(x)).numpy()
  top=np.argsort(-score,axis=2,kind='stable')[:,:,:24]
  np.testing.assert_allclose(np.take_along_axis(score,top,axis=2),np.take_along_axis(score,a[1][:,j],axis=2),atol=1.e-6)
 assert np.all(a[2][:,55:COMMON]==0.)
 print('nomination and repeated addresses verified')
if __name__=='__main__':
 if '--fixture'in sys.argv:check()
 else:build()
