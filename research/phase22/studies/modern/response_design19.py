"""Training views built from the approved historical D sources, before scoring the comparison."""
from response_source19 import *
from response_basis19 import BASIS,BCARD
from types import SimpleNamespace as NS
import math,gc
from threadpoolctl import threadpool_limits
KEY='0fdd6016c14b13abc82d5cb36fefad7d93fe46a2eccd6638504d680a408e72b7'
AXES='a8bdffc3bbe842742f4277c3ce71a8ea9a0fb795814a5b840426e256cf695bc1'
CODES=['Ki','Kd','IC50','EC50']
def fingerprint(rows):
 x=np.empty((len(rows),5,256),dtype='u1');count=np.zeros(len(rows),'i1')
 loc=np.load(H/'where_D.npz')['loc'][rows]
 records={}
 for f,pos,ix in blocks(loc):
  with np.load(f)as z:x[pos]=z['x'][ix]
  records[f.relative_to(R).as_posix()]=sha(f)
  count[pos]+=1
 assert (count==1).all()and x[:,0].any(1).all()
 return x,records
def test():
 f=D/'queries.npz'
 assert sha(f)==FILES[f]
 with np.load(f)as z:
  x=z['x'];s=z['sc']
 assert x.shape==(Q,5,256)
 return x
def get_rows(strict):
 assert sha(CARD)==KEY and sha(BCARD)==AXES
 meta=json.loads(CARD.read_text());bio=json.loads(BCARD.read_text())
 assert sha(DATA)==meta['file']and sha(BASIS)==bio['sha']
 assert meta['script']=='7f9d0012210d6dfd965ff6609a0a846e4590183ef8f149e9440dd6845d929a2b' and sha(HERE/'response_source19.py')=='f48a5952f822f4f495380f4c44473612c2322b5725a817841b7853a6d42c6bf4'and sha(HERE/'response_basis19.py')==bio['code']
 for p in [D/'index.npz',H/'where_D.npz',M/'target.tsv',M/'atlas/join.npz']:
  assert sha(p)==FILES[p]
 f=np.load(DATA)
 r=f['records'];v=f['nm'];u=f['novel']
 if strict:
  ix=u[r[:,0]];r=r[ix];v=v[ix]
 with np.load(BASIS)as z:
  np.testing.assert_array_equal(f['targets'],z['axis'])
  bio={k:z[k]for k in ['sequence','biology','decoy','no_cavity']}
 count=608730 if strict else 639648
 assert len(r)==count and (np.diff(r[:,0])>=0).all()
 x,m=np.unique(r[:,0],return_inverse=True);m=m.ravel().astype('i8')
 ids=np.load(D/'index.npz')['groups'][x].astype('i8')
 pX=3.5-np.log10(v)
 t,e,k,c,d=r[:,1:6].astype('i8').T
 # Positive means target appears active. -1 and +1 are upper/lower bounds on pX.
 direction=np.array([0,1,1,-1,-1],dtype='i8')[c]
 sign=((pX>=.5)&(direction>=0)).astype('i8')-((pX<=-.5)&(direction<=0))
 return NS(rows=x,m=m,scaffold=ids,t=t,e=e,k=k,doc=d,c=direction,p=pX,y=sign,bio=bio,n=len(x))
def cross(r):
 # Opposing records in the same document and endpoint. Omit internally discordant cells.
 eligible=np.flatnonzero(r.y!=0)
 x=np.stack([r.m,r.doc,r.e,r.t],axis=1)
 cells,pos,rev=np.unique(x[eligible],axis=0,return_index=True,return_inverse=True)
 rev=rev.ravel();votes=r.y[eligible]
 taken=np.bincount(rev,weights=votes);sizes=np.bincount(rev)
 good=abs(taken)==sizes
 h=eligible[pos[good]]
 grouped=np.unique(x[h,:3],axis=0,return_inverse=True)[1].ravel()
 yes=r.y[h]>0
 positive=np.bincount(grouped[yes],minlength=grouped.max()+1)
 negative=np.bincount(grouped[~yes],minlength=grouped.max()+1)
 orders=np.argsort(2*grouped+yes,kind='stable')
 n=positive*negative
 g=np.repeat(np.arange(len(n)),n)
 off=np.arange(len(g),dtype='i8')-(n.cumsum()-n)[g]
 first=((positive+negative).cumsum()-(positive+negative))[g]
 l=h[orders[first+negative[g]+off//negative[g]]];o=h[orders[first+off%negative[g]]]
 assert (r.y[l]==1).all()and(r.y[o]==-1).all()and np.all(r.t[l]!=r.t[o])
 for v in (r.e,r.doc,r.m):assert (v[l]==v[o]).all()
 contrast=np.stack((r.m[l],r.e[l],r.t[l],r.t[o]),1)
 # Candidate reversal sets are sampled by target pair, within endpoint, between distinct scaffolds.
 ids=(r.e[l]*T+np.minimum(r.t[l],r.t[o]))*T+np.maximum(r.t[l],r.t[o])
 orient=r.t[l]<r.t[o]
 _,inv=np.unique(ids,return_inverse=True);inv=inv.ravel()
 a=np.bincount(inv,weights=orient).astype('i8');b=np.bincount(inv)-a
 possible=np.flatnonzero((a>0)&(b>0))
 rng=np.random.default_rng(83393)
 key=inv*2+orient
 perm=np.argsort(key,kind='stable')
 begin=(a+b).cumsum()-a-b
 g=np.repeat(possible,np.minimum(64,a[possible]*b[possible]*3))
 i=perm[begin[g]+rng.integers(b[g])]
 j=perm[begin[g]+b[g]+rng.integers(a[g])]
 assert np.all(contrast[i,2]==contrast[j,3])and np.all(contrast[i,3]==contrast[j,2])and np.all(contrast[i,1]==contrast[j,1])
 ok=r.scaffold[contrast[i,0]]!=r.scaffold[contrast[j,0]]
 rect=np.unique(np.stack([contrast[i,0],contrast[j,0],contrast[i,1],contrast[i,2],contrast[i,3]],1)[ok],axis=0)
 say('CONTRASTS',len(contrast),int((n>0).sum()),len(possible),len(rect))
 return contrast,rect
def unit(axis):
 n=np.bincount(axis)
 return (1./n[axis])
def dataset(strict,load=True):
 r=get_rows(strict)
 p,q=cross(r)
 ix=r.m
 assert len(p)>10 and len(q)>10
 # Repeated observations split the per-drug, receptor and endpoint mass.
 _,cells=np.unique((r.m*4+r.e)*T+r.t,return_inverse=True);cells=cells.ravel()
 rep=unit(cells)
 support=np.bincount(r.t,weights=rep,minlength=T)
 coverage=1./np.sqrt(np.bincount(ix,weights=rep)[ix])
 receive=(160./(support[r.t]+20.)).clip(.16,3.)**.27
 # Measurement density, sparse-target sensitivity and direction weights.
 signs=rep*coverage*receive
 report=rep*coverage
 features=np.stack([r.t,r.e,r.k,r.c,r.y],1)
 weight=np.stack([r.p,signs,report,rep],1).astype('f')
 ptr=np.r_[0,np.bincount(ix,minlength=r.n).cumsum()]
 if load:fp,origin=fingerprint(r.rows)
 else:fp,origin=None,None
 relation=r.bio
 return NS(x=fp,inputs=origin,ptr=ptr,attrs=features,mass=weight,strict=strict,rows=r.rows,
  support=support,contrast=p,reverse=q,n=r.n,bio=relation,query=test())
if __name__=='__main__':
 with threadpool_limits(limits=2):
  for a in [False,True]:
   z=dataset(a,False)
   say('STUDY',a,z.n,len(z.attrs),len(np.unique(z.contrast[:,0])),len(np.unique(z.reverse[:,:2])),
      (z.support>0).sum(),np.bincount(1+z.attrs[:,-1]).tolist(),z.mass[:,0].min(),z.mass[:,0].max())
