"""A frozen, 2024-only set of new historical evidence for the expanded catalogue."""
from paths18 import *
from types import SimpleNamespace as NS
HERE=Path(__file__).resolve().parent
BASE=HERE.parent;PAST=BASE/'registry/forward_union'
ROOT=R/'renewal'
CATALOGUE=20429
VIEWS=('semantic_log2_-0.5','semantic_direct','semantic_unfamiliar','semantic_early_strict','semantic_sure_full')
PINS={'registry/forward_union/chronology.npz':'771d32658ac96b7659784dd7c0e2400cf9f8160b360d2ddf5787a8047c603271',
 'registry/union_place/portable.npz':'44460cf8e1282b623e29f86573d05c27fc0cc82499c9f9f199714d2d6adb1785',
 'registry/panel_placement/role_shift/aligned.npz':'094c86884bee304f2c815f2a8f4c0bc7b1c395722e3a83d23ce5060fb0e08aab',
 'registry/full/axis.npz':'e6c37e9d4c7f170a8a3fed7fbb15290e3703990c23ef0f3f8bf4f40418d8b2ad'}
def compressed(f,**data):
 q=tmp(f)
 with q.open('wb')as h:np.savez_compressed(h,**data)
 q.replace(f)
def mark(name):return ROOT/(name+'.json')
def seal(name,files,**kw):
 assert not mark(name).exists()and len(set(files))==len(files)
 write(mark(name),dict(files={p.relative_to(ROOT).as_posix():sha(p)for p in files},utc=time.strftime('%FT%TZ',time.gmtime()),**kw))
 stamp(name,len(files),sha(mark(name)))
def expect(name):
 obj=load(mark(name))
 for p,d in obj['files'].items():assert sha(ROOT/p)==d,p
 return obj
def donors():
 assert LOCAL and SCOPE=='publication' and __debug__
 for p,d in PINS.items():assert sha(R/p)==d
 for f,h in zip([PAST/'training.py',PAST/'chronology.py',BASE/'evaluation/joint_broad_identity18.py'],
  ['29a59c268f02d98cfc4c62153da221364c3498202d4c5d06ea642b0cfc1e77a3',
   '31decb94f0c39bc4ba6bf52b932382a8bfcce6848c1697add1351a31c3e0e6f8',
   'd7de898edb0b8113c91f0cdd5b5182314945f09afa372dcd7056d2a5482a9690']):assert sha(f)==h
 sys.path[:0]=[str(PAST),str(BASE/'evaluation')]
 import training
 from joint_broad_identity18 import canonical
 tl,train=training.loaded()
 tr=tl['train'];te=tl['test'];blocks=tl['train_group'];doc=tl['train_study']
 assert tr.sum()==22294 and te.sum()==21941 and not (tr&te).any()
 assert np.array_equal(tr,(tl['first']==2024)&(tl['last']==2024))
 assert not np.intersect1d(tl['component'][tl['first']==2024],tl['component'][te]).size
 trainrows=np.where(tr)[0];testrows=np.where(te)[0]
 raw=[];alt=[];fp=[];order=[]
 for j,k in enumerate(training.PANELS):
  use=np.flatnonzero(tl['arm']==(j==0))
  v=read(training.source(k),'five','conn','neutral')
  i=tl['origin'][use]
  raw.append(v['conn'][i]);alt.append(v['neutral'][i]);fp.append(v['five'][i]);order.append(use)
 sort=np.argsort(np.concatenate(order));allfp=np.concatenate(fp)[sort]
 assert allfp.shape==(len(te),5,256)
 keep,cluster,_=canonical(allfp[tr],np.concatenate(raw)[sort][tr],np.concatenate(alt)[sort][tr])
 rows=trainrows[keep]
 assert len(keep)==20344 and np.array_equal(cluster[keep],np.arange(len(rows)))
 assert np.array_equal(blocks[rows][cluster],blocks[tr])
 q=np.concatenate([x.ix[x.q]for x in train])
 t=np.concatenate([x.t for x in train])
 y=np.concatenate([x.y for x in train])
 assert tr[q].all()and len(q)==27446
 iq=cluster[np.searchsorted(trainrows,q)]
 keys=iq.astype('i8')*CATALOGUE+t
 u,inverse=np.unique(keys,return_inverse=True)
 n=np.bincount(inverse.ravel());pos=np.bincount(inverse.ravel(),weights=y)
 sign=np.where(pos==n,1,np.where(pos==0,-1,0)).astype('i1')
 m,k=np.divmod(u,CATALOGUE)
 member=rows[m];fold=split(blocks[tr],7)
 assert np.all(fold[keep][cluster]==fold)
 # Retain a deterministic common report component for chemistry alias sets
 # that occur in several papers when constructing within-study sign controls.
 family=doc[member]
 specs=read(A/'union_place/portable.npz','arm','origin',*VIEWS)
 for s in ('arm','origin'):assert np.array_equal(specs[s],tl[s])
 known=read(A/'panel_placement/role_shift/aligned.npz','known')['known']
 assert known.sum()==1593 and len(known)==CATALOGUE
 use=np.r_[trainrows,testrows];slate=np.stack([specs[s][use]for s in VIEWS],1)
 assert np.all((slate>=0)&(slate<CATALOGUE))and np.all(np.diff(np.sort(slate,2),axis=2)>0)
 assert known[slate[:,1]].all()and not known[slate[:,2]].any()
 # Only 2024 labels are persisted here.
 history=ROOT/'update.npz'
 arrays=dict(rows=rows,packed=allfp[rows],labels=sign,reference=m.astype('i4'),targets=k.astype('i4'),study=family,
      block=blocks[rows],assignment=fold[keep],known=known)
 compressed(history,**arrays)
 batch=ROOT/'queries.npz'
 compressed(batch,row=use,packed=allfp[use],slate=slate,fold=np.r_[fold,-np.ones(te.sum(),'i2')],group=tl['component'][use],
     fit_row=np.searchsorted(trainrows,q),fit_t=t,fit_y=y,train_group=blocks[tr],train_cluster=cluster)
 count={str(v):int(np.sum(sign==v))for v in (-1,0,1)}
 stamp('history',len(keep),len(sign),count,np.bincount(fold),np.unique(t).size)
 seal('history',[history,batch],pins=PINS,panels=training.PANEL,prior=training.CHRON,views=VIEWS,
     code=sha(Path(__file__)),plan=sha(HERE/'PLAN.md'),distinct=len(keep),sign=count,new_protein_count=int(np.unique(t[~known[t]]).size),
     represented=int(np.unique(t).size),queries=len(trainrows),later=len(testrows))
def split(key,n):
 u,rev,sz=np.unique(key,return_inverse=True,return_counts=True)
 dest=np.zeros(len(u),'i2');used=np.zeros(n,'i4')
 for b in np.argsort(-sz,kind='stable'):
  j=used.argmin();dest[b]=j;used[j]+=sz[b]
 return dest[rev.ravel()]
if __name__=='__main__':
 if mark('history').exists():expect('history')
 else:donors()
