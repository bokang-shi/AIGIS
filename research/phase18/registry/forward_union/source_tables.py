from training import *
import forward_features as f
SCHEDULE='c7f943a2d4e9172c1892688854079f50a93969dc7491289e5981a55fba718e3e'
HISTORY_BANK='43667eb8a85fc7c76ece0dce43a748915241ab7c967900a5b3a96f9334f06516'
RETRO='02a2e89223c67ba927c736d4a6ae8b35a308f22e463ed6d98656ffef2ab1ffd1'
def context():
 reg=c.read(c.pinned(REG/'date/deploy/common_training.npz',HISTORY_BANK),'tr','guard')
 tr=reg['tr'];c.insist(len(tr)==328497 and str(reg['guard'])==GUARD)
 keep=c.read(c.pinned(E/'publication_guard18.npz',GUARD),'conservative_keep17')
 c.insist(keep['conservative_keep17'][tr].all())
 data=c.read(c.pinned(A.parent/'phase17_2026-12-20/protein/study.npz',RETRO),'i','t')
 axes=c.read(c.pinned(REG/'full/axis.npz'),'legacy_to_row')['legacy_to_row']
 profile=np.unique(np.column_stack((axes[data['t'][tr]],data['i'][tr])),axis=0)
 c.insist(len(profile)==288729 and profile.min()>=0)
 return np.bincount(profile[:,0],minlength=20429)
def tables():
 card=release()
 c.pinned(OLDER/'union_delivery18.py',card['api'])
 counts=context()
 main=c.read(c.pinned(REG/'panel_placement/role_shift/aligned.npz',ALIGNED),'arm','origin','known','compatible','refine',
       'supplement','priority','response','safe','matches')
 known=main.pop('known');available=main.pop('compatible');c.same(counts>0,known)
 for k,data in [('inputs',('strict','specific','queue','confidence','specific_confidence',*f.hist.HISTORY)),('leaders',('base','prior','protected','rarity'))]:
  new=c.read(older(k+'.npz'),'arm','origin',*data)
  for span in ('arm','origin'):c.same(new[span],main[span])
  main.update(new)
 for a,b in zip(f.hist.BOARD,('base','prior','protected')):main[a]=main.pop(b)
 pri=main.pop('rarity')
 tl=schedule()
 for k in ('arm','origin'):c.same(main.pop(k),tl[k])
 return NS(known=known,available=available,x=main,prior=pri,count=counts,tl=tl)
def block(v,ix):return {k:z[ix]for k,z in v.x.items()}
def packet(v,ix):return v.known,v.available,block(v,ix),v.prior,v.count
def metadata():
 return dict(schedule=SCHEDULE,source=history(),study=RETRO,bank=HISTORY_BANK,features=c.sha(CODE/'forward_features.py'),
   tables=c.sha(Path(__file__)),helper=release()['api'])
def alignment(v,d):
 n=len(d.ix);uint=np.arange(n)
 shape=int(n*30)
 labels=np.zeros((n,30),bool);activity=np.zeros_like(labels)
 hidden=np.zeros_like(labels)
 count=0;qq=[];sensor=None
 received=np.full((n,10),-1,'i4')
 vals=np.zeros(n,'i4');gain=np.zeros(n,'f')
 # Assemble the union at its actual laboratory permission. No invalid slot
 # enters training. No unlabelled pair supplies a conditional sign.
 lookup=c.read(older('portable.npz'),'direct')['direct']
 for start in range(0,n,768):
  sl=slice(start,start+768);ix=d.ix[sl]
  rec=f.design(*packet(v,ix));a=rec.ids
  c.same(rec.original,lookup[ix]);received[sl]=rec.original
  eligible=(d.q>=start)&(d.q<start+len(ix))
  q=d.q[eligible]-start;t=d.t[eligible];sign=d.y[eligible]
  i,j=np.nonzero((a[q]==t[:,None])&rec.unique[q])
  c.insist(len(i)==len(np.unique(i)))
  labels[start+q[i],j]=True;activity[start+q[i],j]=sign[i]==1
  hidden[sl]=rec.unique
  if sensor is None:
   sensor=np.empty((shape,rec.candidate.shape[1]),'f')
   query_keys=rec.query_keys;candidate_keys=rec.candidate_keys
  sensor[count:count+len(rec.candidate)]=rec.candidate
  count+=len(rec.candidate);qq.append(rec.query)
  i,j=np.nonzero((rec.original[q]==t[:,None])&(sign[:,None]==1))
  found=np.zeros((len(ix),10),'i1');found[q[i],j]=1
  vals[sl]=found[:,0]
  gain[sl]=((found.cumsum(1)*found)/np.arange(1.,11.)).sum(1)/d.n[sl].clip(min=1)
 c.insist(not ((activity&~labels)|(labels&~hidden)).any())
 c.insist(count==hidden.sum())
 q=np.nonzero(hidden)[0].astype('i4');y=activity[hidden];hit=labels[hidden]
 weight=np.unique(d.doc,return_inverse=True,return_counts=True)
 width=weight[2][weight[1].reshape(-1)]
 return NS(data=sensor[:count],q=q,obs=hit,active=y,query=np.concatenate(qq),weights=width,lead=vals,gain=gain,
   baseline=received,query_keys=query_keys,candidate_keys=candidate_keys,direct_features=rec.direct_features)
def byquery(v,d):
 return np.vstack([f.design(*packet(v,d.ix[i:i+768])).query for i in range(0,len(d.ix),768)])
def earlier():
 j=c.item(c.pinned(OUT/'earlier.json',SCHEDULE));tl,g=loaded()
 c.insist(j['code']==c.sha(CODE/'training.py')and j['schedule']==CHRON)
 c.insist(j['training']=={s.name:acts(s)for s in g})
 return g

