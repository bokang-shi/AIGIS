"""Candidate-wise development projection with pooled cross-role similarity.

All records use the same fixed 12+12+24 nominations. Extra chemical candidates
do not have precomputed links to other nominees. Their relation vector is
zero and their explicit indicator is zero. Link omission never changes a
candidate, supervised example, sampling weight or rank group.
"""
from pair_data18 import *
RDEST=SAVE.parent/'rankteacher'
RATE=.068
PAIRED=('seq','family','pfam','mf','pathway','physical','neighbors','esm_33','esm_domain_33')
def configuration(slot):
 assert 1<=slot<=18
 arm,fold=divmod(slot-1,6)
 return dict(slot=slot,fold=fold,arm=arm,linked=arm!=1,balance=arm==2,seed=410033+fold*193,rate=RATE)

def receptor_context(panel,bank):
 ix=[list(bank['columns']).index(k)for k in PAIRED]
 ids=panel['ids'];n=len(ids)
 z=np.empty((n,24,3*len(ix)+1),'f2')
 role_names=['peak','early','weighted']
 for k in range(0,n,512):
  sl=slice(k,k+512)
  code=ids[sl,:12,None].astype('i4')*20429+ids[sl,None,12:24]
  loc=np.searchsorted(bank['key'],code);same(bank['key'][loc],code)
  values=np.take(bank['relations'][loc],ix,axis=3).astype('f')
  # Every receptor sees the strongest, top-choice and chemical-prior-
  # weighted similarities to nominees on the opposite side.
  anchor=panel['prior'][sl,:24].astype('f').clip(1)**(-.6)
  for a,b,which in ((2,slice(12,24),slice(0,12)),(1,slice(0,12),slice(12,24))):
   top=values.take(0,axis=a)
   score=anchor[:,b]
   normalized=score/score.sum(1,keepdims=True)
   w=(normalized[:,None,:,None]if a==2 else normalized[:,:,None,None])
   raw=np.concatenate([values.max(a),top,(values*w).sum(a),np.ones_like(top[:,:,:1])],2)
   z[sl,which]=raw
 assert np.isfinite(z).all()
 return z,[f'biology_{a}_{b}'for a in role_names for b in PAIRED]+['biology_available']

def panel(meta,name,cfg,bank,limit):
 x=rows(meta,name,limit,name in HELD)
 x['columns']=list(str(v)for v in x['names'])+['nomination_rank','chemical_order']
 if cfg['linked']:
  x['extra'],labels=receptor_context(x,bank)
  x['columns'].extend(labels)
 x['columns']=[f'x_{j:03d}_{v}'for j,v in enumerate(x['columns'])]
 return x

def project(x,q,k):
 assert x['ids'][q,k].min()>=0
 z=np.empty((len(q),len(x['columns'])),'f')
 d=x['x'].shape[2];z[:,:d]=x['x'][q,k]
 z[:,d]=np.log1p(x['prior'][q,k]);z[:,d+1]=(x['prior'][q,k].astype('f')**-.6)*ROLES[k]
 if 'extra'in x:
  z[:,d+2:]=x['extra'][q,np.minimum(k,23)]
  z[k>=24,d+2:]=0.
 return z

def sample(panels,cfg):
 check_roles(*panels)
 fold=cfg['fold'];seed=cfg['seed']
 tapes=[];checks=[];groups=[];outer=[]
 freq=np.zeros(20429,'i8')
 for name,x in zip(HELD,panels):
  assert x['columns']==panels[0]['columns']
  valid=x['fold']!=fold
  q=np.flatnonzero(valid)
  groups.append(x['component'][valid]);outer.append(x['component'][~valid])
  z=x['label'][valid];a=(z==1)
  freq+=np.bincount(x['ids'][valid][a],minlength=20429)
  checks.append(dict(name=name,total=len(q),veto=int((~valid).sum()),active=int(a.sum()),measured=int((z>=0).sum()),
        queries=int(a.any(1).sum()),coactive=int(x['coactive'][valid].sum()),hash=stamp(q.astype('i4'))))
 assert not np.intersect1d(np.concatenate(groups),np.concatenate(outer)).size
 # The balancing factor uses the fitted portion's nominated positives only.
 # Every co-assay, group weight and target count is isolated from the test fold.
 rng=np.random.default_rng(seed)
 for p,x in enumerate(panels):
  valid=x['fold']!=fold;labels=x['label']
  act=(labels==1)&valid[:,None];known=(labels>=0)&valid[:,None]
  observed=act.any(1)
  direct=(act&ROLES).any(1);transfer=(act&~ROLES).any(1)
  admit=(labels!=-2)&valid[:,None]
  topq=observed&valid
  record=known|(admit&(rng.random(labels.shape,dtype='f')<RATE))
  quality=x['weight'].copy()
  if cfg['balance']:
   q,k=np.nonzero(act)
   uplift=np.zeros(len(x['ids']),'f')
   z=freq[x['ids'][q,k]]
   rare=np.clip((55./np.maximum(z,1))**.35,.45,2.9)
   np.maximum.at(uplift,q,rare)
   quality*=np.where(observed,uplift,1.)
   quality*=(1.+.6*(direct&transfer)).astype('f')
  slates={'exposure':np.nonzero(record),'choice':np.nonzero(admit&topq[:,None])}
  a,b=np.nonzero(admit&((direct[:,None]&ROLES)|(transfer[:,None]&~ROLES)))
  ix=np.argsort(2*a+(~ROLES[b]).astype('i4'),kind='stable')
  slates['role']=(a[ix],b[ix]);del a,b,ix
  tapes.append({k:(q.astype('i4'),col.astype('i2'))for k,(q,col)in slates.items()})
  x['quality']=quality
  checks[p].update(sample_size=int(record.sum()),control_hash=stamp(np.packbits(record)),choices=int(slates['choice'][0].size),
          by_role=int(slates['role'][0].size),balance_hash=stamp(quality[valid]))
  log('eligible',checks[p])
 return tapes,checks

def training(panels,tapes,tag):
 total=sum(len(t[tag][0])for t in tapes)
 cols=panels[0]['columns'];data=np.empty((total,len(cols)),'f')
 labels=np.empty(total,'i1');weights=np.empty(total,'f');group=[]
 pos=0
 for x,tape in zip(panels,tapes):
  q,j=tape[tag];sel=slice(pos,pos+len(q))
  labels[sel]=x['label'][q,j]
  weights[sel]=x['quality'][q]
  for m in range(0,len(q),16384):
   end=min(len(q),m+16384)
   data[pos+m:pos+end]=project(x,q[m:end],j[m:end])
  if tag!='exposure':
   batch=q if tag=='choice'else q*2+(~ROLES[j]).astype('i4')
   sizes=np.diff(np.r_[0,np.flatnonzero(np.diff(batch))+1,len(batch)])
   if len(batch):
    assert np.all(sizes>0) and sizes.sum()==len(q)and (np.diff(batch)>=0).all()
    assert np.all(np.maximum.reduceat(labels[sel],np.r_[0,np.cumsum(sizes)[:-1]])==1)
    group.extend(sizes.tolist())
  pos+=len(q)
 assert pos==total and total>0
 assert not (labels<-1).any() and np.isfinite(data).all() and np.all(weights>0)
 return data,labels,weights,group

