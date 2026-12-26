"""Construct molecular evidence on donor proteins for episodic transfer."""
from episodic18 import *
from scipy import sparse
K=24
FEATURES=['mass','smooth','specific','hits','fraction','specific_fraction','smooth_fraction','activity_rate','endpoint','quantified','relative_potency','support','degree','maximum','focus','concentration','high_reliability','observed_fraction']
def exact_only(p):
 if '_usable_px' not in p:
  z=read(I/'evaluation/assay_intervals.npz','row17','continuous_ok','exact','i','t','y','px','doc')
  # Screen on the original event mask first. No censored value is used as an exact pX.
  rows=z['row17'];allowed=np.full(int(rows.max())+1,-1,'i4')
  allowed[p['tr']]=np.arange(len(p['tr']))
  idx=allowed[rows];use=(idx>=0)&z['continuous_ok']&z['exact']
  ix=idx[use];n=len(p['tr'])
  assert np.array_equal(p['lig'][p['x'][ix]],z['i'][use])
  assert np.array_equal(p['target'][ix],axis()['legacy_to_row'][z['t'][use]])
  assert np.array_equal(p['trdoc'][ix],z['doc'][use]) and np.array_equal(p['label'][ix],z['y'][use])
  val=z['px'][use];assert np.isfinite(val).all()
  cnt=np.bincount(ix,minlength=n);mid=np.bincount(ix,weights=val,minlength=n)/cnt.clip(1)
  p['_usable_px']=np.where(cnt>0,mid,np.nan).astype('f')
 return p['_usable_px']
def donor_tables(p,a,ep):
 train=ep['train'];donors=ep['donors'];n=len(p['lig']);w=len(donors)
 t=np.searchsorted(donors,a['t'][train]);r=a['x'][train];label=p['label'][train];px=exact_only(p)[train];end=p['end'][train]
 assert (t<w).all() and np.array_equal(donors[t],a['t'][train])
 # Each compound-receptor pair has total weight one. Discordant event
 # measurements are represented by fractions, never resolved by majority.
 uniq,ic,cnt=np.unique(r.astype('i8')*w+t,return_inverse=True,return_counts=True)
 ic=ic.ravel();rows=uniq//w;cols=uniq%w
 def mean(v):
  return (np.bincount(ic,weights=np.asarray(v,'f'))/cnt).astype('f')
 yes=mean(label)
 seen=np.bincount(cols,minlength=w);rates=(1+np.bincount(cols,weights=yes,minlength=w))/(2+seen)
 density=np.bincount(rows)
 rel=1/np.sqrt(density[rows].clip(1))
 base=rel.astype('f')
 def coo(flag):
  return sparse.csr_matrix((base*flag,(rows,cols)),shape=(n,w))
 mag=np.where(np.isfinite(px),np.clip((px-6)/3,-1.2,1.2),0.)
 return dict(ones=coo(1.),positive=coo(yes),exact=coo(mean(np.isfinite(px))),endpoint=coo(mean(end)),
             potency=coo(mean(mag)),density=coo(np.log1p(density[rows]).astype('f')*.35),
             rates=rates.astype('f'),support=np.log1p(seen).astype('f')/7.)
def block_votes(tab,ix,sim,focus):
 n,k=ix.shape
 assert sim.shape==focus.shape==(n,k) and np.all(sim[:,0:1]>=sim)
 rowptr=np.arange(0,(n+1)*k,k)
 def graph(v):
  return sparse.csr_matrix((v.astype('f',copy=False).ravel(),ix.ravel(),rowptr),shape=(n,tab['ones'].shape[0]))
 rank=np.arange(1,k+1,dtype='f')[None,:]
 near=graph(np.exp((sim-sim[:,:1])*17.)*np.power(rank,-.28))
 soft=graph(np.exp((sim-sim[:,:1])*6.)*np.power(rank,-.15))
 hard=graph(np.exp((focus-focus.max(1,keepdims=True))*32.)*np.power(rank,-.34))
 evidence=(near@tab['ones']).toarray()
 assert (evidence.max(1)>0).all()
 idx=np.argpartition(-evidence,K,axis=1)[:,:K]
 i=np.arange(n)[:,None];order=np.lexsort((idx,-evidence[i,idx]),axis=1)
 idx=idx[i,order];mass=evidence[i,idx];observed=mass>0
 def value(g,key='ones'):
  a=(g@tab[key]).toarray()
  return a[i,idx]
 def share(v):return v/v.sum(1,keepdims=True).clip(1e-9)
 def broad(v):return np.broadcast_to(v,mass.shape)
 w=mass.clip(1e-9);sm=value(soft);sp=value(hard)
 occ=value(graph(np.ones((n,k),dtype='f')))
 prob=value(near,'positive')/w
 data=[np.sqrt(share(mass)),np.sqrt(share(sm)),np.sqrt(share(sp)),np.log1p(occ)/3,
  prob,value(hard,'positive')/sp.clip(1.e-9),value(soft,'positive')/sm.clip(1.e-9),tab['rates'][idx],
  value(near,'endpoint')/w,value(near,'exact')/w,value(near,'potency')/w,tab['support'][idx],
  value(near,'density')/w,broad(sim[:,:1]),broad(focus.max(1,keepdims=True)),broad(share(mass)[:,:1]),
  np.abs(prob-.5)*2.,broad(observed.sum(1,keepdims=True)/K)]
 assert len(FEATURES)==len(data)
 x=np.stack(data,-1).astype('f2');assert np.isfinite(x).all()
 x[~observed]=0.;idx[~observed]=0
 return idx.astype('i2'),x
def aggregate(tab,z,block=1024):
 n=len(z['index']);ids=np.empty((n,K),'i2');features=np.empty((n,K,len(FEATURES)),'f2')
 for s in range(0,n,block):
  sl=slice(s,s+block);ids[sl],features[sl]=block_votes(tab,z['index'][sl],z['sim'][sl].astype('f'),z['focus'][sl].astype('f'))
 return ids,features
def targets(p,a,ep):
 select=~ep['train']&a['single'][a['x']]
 q=np.searchsorted(ep['query'],a['x'][select]);t=np.searchsorted(ep['rec'],a['t'][select]);y=p['label'][select]
 assert (q<len(ep['query'])).all()and(t<len(ep['rec'])).all()
 v=q.astype('i8')*len(ep['rec'])+t
 k,inv,cnt=np.unique(v,return_inverse=True,return_counts=True)
 rate=np.bincount(inv.ravel(),weights=y)/cnt
 assert len(np.unique(k//len(ep['rec'])))==len(ep['query'])
 return ((k//len(ep['rec'])).astype('i4'),(k%len(ep['rec'])).astype('i4'),
         np.where((rate>0)&(rate<1),-1,rate).astype('i1'))
def get_votes(p,fit,a,ep):
 stem=cache_path(fit,ep['kind'],ep['fold'])
 f=stem.with_name('votes_'+stem.name);side=f.with_suffix('.json')
 h=dict(retrieval=sha(stem),code=sha(Path(__file__)),source=identity(p),assays=sha(I/'evaluation/assay_intervals.npz'),features=FEATURES,k=K)
 if side.is_file() and f.is_file():
  ref=load(side)
  if ref['h']==h and ref['hash']==sha(f):return read(f)
 z=cached(fit,p,ep);tab=donor_tables(p,a,ep);idx,feat=aggregate(tab,z);q,t,y=targets(p,a,ep)
 state=dict(index=idx,features=feat,q=q,t=t,y=y)
 save(f,**state)
 write(side,dict(h=h,hash=sha(f),queries=len(idx),labels=len(y)))
 return state
def prepare(fit):
 p=selected(fit)[0];a=design(p);ledger=[]
 for kind in ('sequence','family'):
  for ep in episodes(p,kind,a):
   t=time.time()
   z=get_votes(p,fit,a,ep)
   f=cache_path(fit,kind,ep['fold'])
   path=f.with_name('votes_'+f.name)
   r=load(path.with_suffix('.json'))
   ledger.append(dict(kind=kind,fold=ep['fold'],ref=r['hash'],queries=r['queries'],labels=r['labels'],active=int((z['y']==1).sum()),weak=int((z['y']==0).sum()),ambiguous=int((z['y']<0).sum())))
   stamp(fit,ledger[-1],round(time.time()-t,3))
 f=F/'nested'/(fit+'_votes.tsv');table(f,ledger)
 done('nested_votes_'+fit,[f],source=identity(p),representation=FEATURES)
def external(p,query=None):
 a=design(p);ep={'train':np.ones(len(a['t']),bool),'donors':np.arange(len(a['d']))}
 tab=donor_tables(p,a,ep)
 if query is not None:return aggregate(tab,query)
 ids=[];scores=[]
 for lo in range(0,len(p['ix']),4096):
  z=read(O/'ligands'/p['name']/f'b{lo:06d}.npz','ref','index','sim','views')
  assert str(z['ref'])==groupcheck(p)
  v=z['views'][:,0,:128].astype('f')
  batch=dict(index=z['index'][:,0,:128],sim=z['sim'][:,0,:128].astype('f2'),focus=(.45*v[:,:,0]+.30*v.max(2)+.25*v.mean(2)).astype('f2'))
  i,x=aggregate(tab,batch);ids.append(i);scores.append(x)
 return np.concatenate(ids),np.concatenate(scores)
if __name__=='__main__':prepare(sys.argv[1]if len(sys.argv)>1 else NAMES[SLOT-1])
