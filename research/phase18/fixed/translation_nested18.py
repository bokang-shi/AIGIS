"""Grouped C/P23 historical distillation with a fresh 128-position proposal.

Only the per-receiver native candidate addresses, historical predictions
and a global molecular proposal influence inference. Labels are absent for
the outer recipients and the 3,532 earlier orders remain fixed.
"""
from translation_attach18 import *
import series_bridge18 as prior
from observed_train18 import prior_values
META=REPORT/'translation_attach.json';SEED0=921155
SOURCES=('translation_attach18','translation_nested18','translation_net18','translation_fit18','translation_data18',
 'series_bridge18','observed_train18','series_trees18','series_locations18','series_paths18','features','bench')
MODES=VARIANTS+('combined','only','masked')
TASKS=prior.OBJECTIVES
TESTS=[('channel','measured'),('channel','binary'),('channel','reassigned'),('binary','measured'),
 ('combined','measured'),('combined','channel'),('combined','masked'),('combined','only')]
TAGS=('all','measured','active','weak','broad_negative','broad_proxy','positive_only','coincident')
DASH=REPORT/'translation_attach.json'
def source(k):
 assert sha(ADDRESS)==APIN
 rec=json.loads(TRACE.read_text())
 assert rec['source']==sha(HERE/'translation_attach18.py')and rec['inputs']==sha(RECEIPT)
 assert rec['candidate_map']==APIN and rec['held_labels']==0 and rec['queries']==N
 assert rec['models']==[sha(fit.meta(v))for v in VARIANTS]
 assert rec['files'][ALLCAND.name]==sha(ALLCAND)and rec['features']==sha(INDEX)
 z=read(ALLCAND);matrix=np.load(INDEX,mmap_mode='r')
 assert tuple(z['columns'])==EVIDENCE and tuple(z['arms'])==VARIANTS
 assert matrix.shape==(N,CAP,len(VARIANTS),len(EVIDENCE))
 return z,matrix
def map_ids(z,ids,k,eligible):
 reverse=z['reverse'][:,k]
 np.testing.assert_array_equal(ids,np.where(reverse>=0,take(z['packed'],reverse),-1))
 validate(z['extra'],eligible)
 # Restrict novelty to this receiver's own eligible nominee IDs.
 external=z['extra'].copy()
 for start in range(0,len(ids),384):
  sl=slice(start,start+384)
  duplicate=(external[sl,:,None]==ids[sl,None,:]).any(2)
  part=external[sl];part[duplicate]=-1
 merged=np.column_stack((ids,external))
 address=np.column_stack((reverse,np.broadcast_to(np.arange(EXTEND)+COMMON,external.shape))).astype('i2')
 address[merged<0]=-1
 np.testing.assert_array_equal(np.where(address>=0,take(np.column_stack((z['packed'],z['extra'])),address),-1),merged)
 validate(merged,eligible,pad=True)
 assert np.sum(merged>=0,axis=1).min()>=EXTEND
 return merged,address
def training_labels(a,ids):
 tr=a['tr'];te=a['te'];x=read(BANK/'bank_later.npz','fold','pos','neg')
 k=x['fold'][te[0]];np.testing.assert_array_equal(te,np.flatnonzero(x['fold']==k))
 y=np.zeros_like(ids,dtype='i1')
 q,j=np.where(ids[tr]>=0);queries=tr[q];keys=queries.astype('i8')*TGT+ids[queries,j]
 assert not np.intersect1d(queries,te).size
 for field,val in (('pos',1),('neg',-1)):
  idx=x[field]
  idx=np.sort(idx[x['fold'][idx//TGT]!=k])
  loc=keys==idx[np.searchsorted(idx,keys).clip(max=len(idx)-1)]
  assert not y[queries[loc],j[loc]].any()
  y[queries[loc],j[loc]]=val
 assert not y[te].any()and not y[ids<0].any()
 np.testing.assert_array_equal(y[:,:NATIVE],a['y'])
 return y
def sample_extended(data,ids,y):
 basic=prior.sample(data);q,j=basic['q'],basic['j']
 fixed=np.zeros(ids.shape,bool)
 fixed[q,j]=True
 tr=data['tr'];te=data['te'];groups=data['groups']
 extra=ids[:,NATIVE:]>=0
 top=extra.cumsum(axis=1)<=18
 full=top|(y[:,NATIVE:]!=0)
 weight=np.ones_like(y,dtype='f')
 rng=np.random.default_rng(SEED0)
 # Sample unknown interactions only as reporting/ranking competitors,
 # never negative sign labels. Retain every measured sign with weight 1.
 prob=.094
 keep=extra&(full|(rng.random(extra.shape)<prob))
 fixed[:,NATIVE:]=keep;fixed[te]=False
 q0,j0=np.where(fixed);at=j0>=NATIVE
 assert np.all((y[tr]!=0)<=fixed[tr])
 np.testing.assert_array_equal(q,q0[~at]);np.testing.assert_array_equal(j,j0[~at])
 assert not np.intersect1d(groups[q0],groups[te]).size
 # Recover exact inverse sampling weights from the prior draw. De-normalize
 # the sampled values by their deterministic lower and upper strata.
 size=np.bincount(groups[tr]);cluster=(1.+size[groups[q0]]/96.)**(-.19)
 factor=basic['weight']/cluster[~at];factor/=factor.min()
 assert np.all(np.minimum(np.abs(factor-1.),np.abs(factor-1./.17))<1.e-4)
 w=cluster.copy()
 w[~at]*=np.where(factor<2,1.,1./.17)
 w[at]*=np.where(full[q0[at],j0[at]-NATIVE],1.,1./prob)
 w/=w.mean()
 return dict(q=q0,j=j0,target=y[q0,j0],weight=w.astype('f'))
def supplement(z,ids):
 h=np.zeros((TGT,len(TAGS)),'f')
 h[z['axis']]=np.log1p(z['mass'])
 return h
def gather(data,history,index,addr,stats,ids,q,j):
 # Missing native information is explicitly missing in new nominations.
 # It must never be implicitly copied from an unrelated receiver.
 count=len(q);use=j<NATIVE
 sections={}
 for name,arr,tags in [('native',data['x'],data['names']),('historical',history[0],history[1])]:
  y=np.full((count,len(tags)),np.nan,'f')
  for i in range(0,count,32768):
   sel=slice(i,i+32768)
   u=use[sel];block=y[sel]
   block[u]=arr[q[sel][u],j[sel][u]]
  sections[name]=(y,[name+'/'+t for t in tags])
 address=addr[q,j];assert np.all(address>=0)and (ids[q,j]>=0).all()
 extra=np.empty((count,len(VARIANTS),len(EVIDENCE)),'f')
 for i in range(0,count,32768):
  sl=slice(i,i+32768);extra[sl]=index[q[sl],address[sl]]
 assert np.isfinite(extra).all()
 for k,arm in enumerate(VARIANTS):sections[arm]=(extra[:,k],[arm+'/'+tag for tag in EVIDENCE])
 sections['support']=(stats[ids[q,j]],['support/'+s for s in TAGS])
 return sections
def select(groups,mode):
 cols=[]if mode=='only'else['native','historical']
 cols+=['support']
 if mode in ('combined','only'):cols+=list(VARIANTS)
 if mode in VARIANTS:cols+=[mode]
 assert mode in MODES
 # The masked method retains the expanded roster and target support but
 # no direct molecular scores. A control for the nomination itself.
 x=np.column_stack([groups[key][0]for key in cols])
 fields=sum([groups[key][1]for key in cols],[])
 assert x.shape[1]==len(fields)==len(set(fields))
 return x,fields
def run(k):
 assert ON_CX3 and 0<=k<4
 start=time.time();z,index=source(k);d=prior.load_native(k);te=d['te']
 prior_z,pin=prior_values(k,d);history=prior.construct(d['x'],d['ids'],d['names'],prior_z)
 del prior_z;gc.collect()
 eligible=read(BANK/'bank_later.npz','ok')['ok']
 ids,address=map_ids(z,d['ids'],k,eligible);y=training_labels(d,ids)
 sample=sample_extended(d,ids,y)
 q,j=sample['q'],sample['j'];stats=supplement(z,ids)
 ii,jj=np.where(ids[te]>=0)
 fitting=gather(d,history,index,address,stats,ids,q,j)
 hold=gather(d,history,index,address,stats,ids,te[ii],jj)
 seed=SEED0+k*9601
 cfg=dict(outer=k,seed=seed,code={n:sha(HERE/(n+'.py'))for n in SOURCES},bank=sha(BANK/'bank_later.npz'),native=d['sources'],
    sampling=digest(np.column_stack((q,j))),labels=digest(sample['target']),held_labels=0,trained=len(q),held=len(te),
    reference=pin,staging=sha(TRACE),nominees=digest(ids),nested=digest(address),
    train_groups=digest(np.unique(d['groups'][q])),held_groups=digest(np.unique(d['groups'][te])),
    methods=list(MODES),heads=list(TASKS),external=int((j>=NATIVE).sum()),external_test=int((jj>=NATIVE).sum()),
    extra_active=int(((j>=NATIVE)&(sample['target']==1)).sum()),extra_weak=int(((j>=NATIVE)&(sample['target']==-1)).sum()),
    parameters=dict(common=COMMON,native=NATIVE,new=EXTEND),lightgbm=str(prior.lgb.__version__))
 stamp=fit.config_key(cfg)
 log('validated nested enrollment',k,len(q),len(ii),stamp)
 del d,history;gc.collect()
 results={};files=[]
 for arm in MODES:
  x,cols=select(fitting,arm);v,names=select(hold,arm);assert cols==names
  part=np.zeros((*ids[te].shape,len(TASKS)),'f')
  for ordinal,task in enumerate(TASKS):
   model,output=prior.fit_one(arm,task,x,cols,sample,seed,FITS/'nested'/str(k),stamp)
   probs=model.predict(v,raw_score=True,num_threads=THREADS)
   assert np.isfinite(probs).all()
   test=np.array([0,1,len(v)-1,9,3,1,17])
   np.testing.assert_array_equal(probs[test],model.predict(v[test],raw_score=True,num_threads=THREADS))
   np.testing.assert_array_equal(probs[:1],model.predict(v[:1],raw_score=True,num_threads=THREADS))
   part[ii,jj,ordinal]=probs
   files.extend(output);del model
  results[arm]=part
  del x,v;gc.collect()
  log('sealed',arm,k,len(cols),round(time.time()-start,1))
 packet=compressed(P/f'nested_{k}.npz',q=te,ids=ids[te],heads=np.array(TASKS),**results)
 done(f'translation_nested_{k}',[packet,*files],configuration=cfg,signature=stamp,seconds=time.time()-start)
 log('completed',k,sha(packet))
if __name__=='__main__':run(SLOT-1)
