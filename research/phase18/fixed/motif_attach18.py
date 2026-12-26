"""Seal all direct rankings before measured-only analysis.

The common supplemental slate uses only three comparable registration
objectives across the three fits. The peer head contributes features only in
the context fit in which it was trained. No knowledge of an outcome address
enters feature generation, voting, or direct ranking.
"""
from bench import *
import motif_learn18 as core
from motif_features18 import MODEL,CACHE,DIR,ROLE
from motif_teacher18 import verified_labels
from motif_dictionary18 import scorecards
from alias_projection18 import FILE,PINS
from series_paths18 import compressed,digest
from scipy.special import logsumexp
import gc,subprocess
NATIVE=99;EXTRA=24;SIZE=NATIVE+EXTRA
MODELS0=core.m.CONFIGS
SUPP=DIR/'supplement.npz';RAW=DIR/'raw.npz';LOG=REPORT/'motif_attach.json'
MATRIX=CACHE/'addresses.npy'
VARS=('report','active','signed','grade','relative','peer',
 'report_logp','report_gap','report_surplus','report_information',
 'active_logp','active_gap','active_surplus','active_information',
 'peer_logp','peer_gap','peer_surplus','peer_information',
 'evidence_shift','positive_shift','decision_ratio','assay_adjusted','preference','peer_excess')
FEATURES=tuple(i for i,k in enumerate(VARS)if not k.startswith('peer'))
def compatible(name,check_files=True):
 root,f,p,receipt=core.locations(name)
 card=json.loads(receipt.read_text());spec=card['configuration'];key=card['signature']
 assert core.signature(spec)==key and spec['role']==ROLE and spec['assessed_labels']==0
 assert spec['name']==name and spec['test_rows']==N and spec['seed']==core.m.SEED
 assert spec['code']==sha(HERE/'motif_learn18.py') and spec['model']==sha(HERE/'motif_model18.py')
 assert tuple(spec['heads'])==core.m.HEADS and tuple(spec['orders'])==core.ORDERS
 assert spec['epochs']==core.m.EPOCHS and tuple(spec['saves'])==core.m.SAVES
 assert spec['source']['labels']==sha(REPORT/'motif_teacher.json')
 assert spec['source']['dictionaries']==[sha(REPORT/(scorecards(j)+'.json'))for j in range(4)]
 assert [e['epoch']for e in card['performance']]==list(range(1,core.m.EPOCHS+1))
 assert all(e['rows']==spec['rows']and np.isfinite(e['objective']).all()for e in card['performance'])
 assert len(card['weights'])==len(core.m.SAVES)
 assert max(max(t.values())for t in card['parity'].values())<.001
 if check_files:
  for item,pin in card['weights'].items():assert sha(root/key[:20]/item)==pin
 assert card['files'][p.name]==sha(p)and card['matrix']==sha(f)
 data=read(p);x=np.load(f,mmap_mode='r')
 assert x.shape==(N,2117,len(core.m.HEADS))and x.dtype==np.float32
 assert data['top'].shape==(N,len(core.ORDERS),24)
 assert tuple(data['views'])==core.ORDERS and tuple(data['heads'])==core.m.HEADS
 assert digest(data['receptor'])==spec['receptors']
 return x,data,card,sha(receipt)
def native():
 assert sha(FILE)==PINS[FILE.name]
 z=read(FILE,'eligible','packed','reverse')
 assert z['eligible'].sum()==2117 and z['packed'].shape==(N,NATIVE)and z['reverse'].shape==(N,4,72)
 validate(z['packed'],z['eligible'],pad=True)
 return z
def vote(order):
 # No peer head or unordered native union may influence these proposals.
 indices=[core.ORDERS.index(k)for k in ('active','conditional','balanced')]
 terms=order[:,:,indices]
 n=len(order);weight=np.broadcast_to(2./(2.+np.arange(terms.shape[-1])),terms.shape)
 flat=(TGT*np.arange(n,dtype='i8')[:,None,None,None]+terms).ravel()
 support=np.bincount(flat,weights=weight.ravel(),minlength=TGT*n).reshape(n,TGT)
 rank=np.argsort(-np.round(support,10),axis=1,kind='stable')[:,:EXTRA]
 assert (take(support,rank)>0.).all()
 return rank.astype('i2')
def describe(x,ids,prior,use_peer):
 # ids indexes only the output axis. Absolute and competition-aware
 # features are row-local. No distribution across test molecules is used.
 i=np.arange(len(x))[:,None]
 a=x[i,ids]
 fields=[a];norm=[]
 for j in (0,1,5):
  logits=x[:,:,j]
  score=logits-logsumexp(logits,axis=1)[:,None]
  norm.append(take(score,ids))
  leader=logits.max(1)[:,None]
  threshold=np.partition(logits,-10,axis=1)[:,-10][:,None]
  entropy=-(np.exp(score)*score).sum(1)[:,None]
  observed=a[:,:,j]
  fields.append(np.stack([norm[-1],observed-leader,observed-threshold,np.broadcast_to(entropy,ids.shape)],axis=-1))
 asm=np.stack([a[:,:,0]-prior[0,ids],a[:,:,1]-prior[1,ids],norm[1]-norm[0],
   norm[0]+log_expit(a[:,:,2]),norm[1]+.36*np.tanh(a[:,:,3])+.54*np.tanh(a[:,:,4]),norm[2]-norm[0]],axis=-1)
 y=np.concatenate(fields+[asm],axis=-1)
 assert y.shape==(*ids.shape,len(VARS))
 if not use_peer:y[:,:,[i for i,k in enumerate(VARS)if k.startswith('peer')]]=0.
 return y
def attach():
 assert ON_CX3
 begin=time.time();z=native()
 items=[compatible(tag)for tag in MODELS0]
 arrays,pack,records,pins=zip(*items)
 template=pack[0];axis=template['receptor']
 np.testing.assert_array_equal(axis,np.flatnonzero(z['eligible']))
 teacher,a=verified_labels();assert a==records[0]['configuration']['source']['labels']
 assert np.array_equal(core.m.biases(teacher),template['biases'])
 counts=np.zeros((TGT,2),'i4')
 for j in range(2):
  keep=(teacher['value'][:,3]>0)&(teacher['value'][:,2]==j)
  counts[axis,1-j]=np.bincount(teacher['index'][keep],minlength=len(axis))
 del teacher;gc.collect()
 compare=('source','seed','learner_roster','rows','role','orders','heads','epochs','saves','batch','sparse_updates','amp','receptors')
 for j,(p,r)in enumerate(zip(pack,records,strict=True)):
  for name in compare:assert r['configuration'][name]==records[0]['configuration'][name]
  for field in ('biases','receptor'):np.testing.assert_array_equal(p[field],template[field])
  assert [e['roster']for e in r['performance']]==[e['roster']for e in records[0]['performance']]
  validate(p['top'].reshape(-1,24),z['eligible'])
  # Independent stable-rank reproduction on a registered sample.
  ids=np.r_[0,N-1,np.random.default_rng(71409).choice(N,161,replace=False)]
  np.testing.assert_array_equal(core.rank_all(arrays[j][ids],axis),p['top'][ids])
 order=np.stack([p['top']for p in pack],axis=1)
 extra=np.empty((N,EXTRA),'i2')
 shape=(N,SIZE,len(MODELS0),len(VARS))
 addr=np.full(TGT,-1,'i4');addr[axis]=np.arange(len(axis))
 tmp=MATRIX.with_suffix('.tmp.npy')
 grid=np.lib.format.open_memmap(tmp,mode='w+',dtype='f2',shape=shape)
 for first in range(0,N,128):
  sl=slice(first,first+128);extra[sl]=vote(order[sl])
  ix=np.column_stack((z['packed'][sl],extra[sl]))
  selected=addr[ix.clip(min=0)].clip(min=0)
  for j,arr in enumerate(arrays):
   x=describe(arr[sl],selected,template['biases'],MODELS0[j]=='context')
   x[ix<0]=0.;grid[sl,:,j]=x
 pick=np.array([83,N-1,2,8,83])
 np.testing.assert_array_equal(extra[pick],vote(order[pick,::-1]))
 for j,arr in enumerate(arrays):
  ix=np.column_stack((z['packed'][pick],extra[pick]))[:,::-1]
  selected=addr[ix.clip(min=0)].clip(min=0)
  x=describe(arr[pick],selected,template['biases'],MODELS0[j]=='context')
  x[ix<0]=0.
  np.testing.assert_allclose(x[:,::-1].astype('f2').astype('f'),grid[pick,:,j].astype('f'),atol=.001,rtol=.001)
 assert np.isfinite(grid).all()
 grid.flush();del grid;tmp.replace(MATRIX)
 validate(extra,z['eligible'])
 # The untrained peer-based order in either non-context model is invalid
 # for reporting. Masking exposes any use as an invalid target address.
 valid=np.ones((len(MODELS0),len(core.ORDERS)),bool);valid[:-1,core.ORDERS.index('context')]=False
 order[:,~valid]=-1
 compressed(RAW,top=order[...,:10],valid=valid,models=np.array(MODELS0),methods=np.array(core.ORDERS))
 compressed(SUPP,extra=extra,support=counts,prior=template['biases'],axis=axis)
 cfg=dict(file=sha(Path(__file__)),models=list(pins),scope=ROLE,labels=0,addresses=PINS[FILE.name],extra=EXTRA,
   matrix=sha(MATRIX),shape=shape,features=VARS,order=MODELS0)
 done(LOG.stem,[RAW,SUPP],configuration=cfg,seconds=time.time()-begin)
 log('verified matched motif delivery',shape,round(time.time()-begin,1))
def examine():
 assert ON_CX3
 proof=json.loads(LOG.read_text());cfg=proof['configuration']
 assert cfg['labels']==0 and cfg['file']==sha(Path(__file__))
 for f in (RAW,SUPP):assert proof['files'][f.name]==sha(f)
 path=BANK/'bank_later.npz'
 raw=read(path,'pos','neg','ok');key=np.sort(np.r_[raw['pos'],raw['neg']])
 assert len(key)==31227 and np.diff(key).min()>0
 q,t=np.divmod(key,TGT);a=np.flatnonzero(raw['ok'])
 ix=np.searchsorted(a,t);np.testing.assert_array_equal(a[ix],t)
 out=[]
 for j,name in enumerate(MODELS0):
  fp,z,_,receipt=compatible(name,False);assert cfg['models'][j]==receipt
  np.testing.assert_array_equal(z['receptor'],a)
  y=fp[q,ix]
  if name!='context':y[:,-1]=0.
  out.append(y)
 z=np.stack(out,axis=1)
 assert np.isfinite(z).all()
 p=compressed(DIR/'analysis/measured_only.npz',q=q.astype('i4'),t=t.astype('i2'),values=z)
 done('motif_measured',[p],bank=sha(path),parent=sha(LOG),total=len(q),source=sha(Path(__file__)),read_only=True)
def fixture():
 assert not ON_CX3
 z=native()
 k=2117;n=19;axis=np.flatnonzero(z['eligible'])
 rng=np.random.default_rng(17231)
 prior=rng.normal(size=(6,k)).astype('f')
 score=rng.normal(size=(n,k,6)).astype('f')
 order=np.stack([core.rank_all(score,axis)for _ in MODELS0],axis=1)
 result=vote(order)
 assert np.array_equal(vote(order[::-1,::-1]),result[::-1])
 bad=order.copy();bad[:,:,core.ORDERS.index('context')]=-1
 np.testing.assert_array_equal(vote(bad),result)
 idx=np.searchsorted(axis,result)
 v=describe(score,idx,prior,False)
 assert v.shape==(n,EXTRA,len(VARS))and len(FEATURES)<len(VARS)
 score[:,:,-1]+=rng.normal(size=score.shape[:2])*5
 np.testing.assert_array_equal(v,describe(score,idx,prior,False))
 ctx=describe(score,idx,prior,True)
 np.testing.assert_array_equal(ctx[:,:,FEATURES],v[:,:,FEATURES])
 assert np.isfinite(ctx).all()
 valid=np.ones((len(MODELS0),len(core.ORDERS)),bool);valid[:-1,core.ORDERS.index('context')]=False
 order[:,~valid]=-1
 assert np.all(order[:,~valid]<0)and np.all(order[:,valid]>=0)
 print('verified blinded common slate, unavailable peer masking and batch independence',v.shape)
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 elif '--attach'in sys.argv:attach()
 elif '--measured'in sys.argv:examine()
 else:
  for command in ('--attach','--measured'):subprocess.run([sys.executable,'-Bu',str(Path(__file__)),command],check=True)
