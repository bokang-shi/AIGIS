"""Archive-controlled language and graph projections for previously unassayed targets."""
from linked_bank18 import *
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from types import SimpleNamespace
import gc
HERE=Path(__file__).resolve().parent
PIN=load(HERE/'citation_sources18.json')
HORIZON=load(HERE/'horizon_sources18.json')
DATES=DAYS+['2023_05'];LAST=DATES[-1]
DENSE='72fb177ccad65a552bb91996e8cccab99d73dd69483cf1698e3894507ec6dbad'
LANG='47db9ba7b56444138754f18e8b6c28e0da475e8bd240b04778aaf0a15bb4211d'
VIEWS=('title','role','recent','biology','context')
REACTIONS=['active','assay','sign']
CHANNELS=['structured','language','citation','fused','deranged']
def prior(date):
 key='horizon_historical_'+date
 f=PRIVATE/'publication/journal'/(key+'.json');assert sha(f)==HORIZON[key]
 [(name,h)]=[(n,v)for n,v in load(f)['files'].items()if n.endswith('profile.npz')]
 path=PRIVATE/name.replace(chr(92),'/');assert sha(path)==h
 return read(path)
def data(date):
 c=PRIVATE/'chemistry/citations'/(date+'.json');assert sha(c)==PIN[date]
 p=load(c);assert sha(c.with_suffix('.npz'))==p['sha256']and p['release']==date
 text=read(c.with_suffix('.npz'))
 axis=read(file('registry/full/axis.npz'),'acc','axis_sha256')
 x=foundation(date+'/early')
 z=prior(date)
 assert x['axis']==z['axis']==axis['axis_sha256']
 assert len(text['acc'])==len(set(text['acc']))==p['entry_matches']
 names=dict(zip(text['acc'].astype(str),range(len(text['acc']))))
 ids=np.array([names.get(v,-1)for v in axis['acc']])
 keep=z['present'];assert ((ids>=0)|~keep).all()
 assert np.max(text['years'])<=int(date[:4])
 a=np.flatnonzero(~x['risk']);u=np.flatnonzero(x['risk'])
 assert np.array_equal(np.unique(x['target']),a) and np.all((x['response']>=0)&(x['response']<=1))
 return SimpleNamespace(date=date,ids=ids,prior=z,earlier=x,valid=keep,raw=text,measured=a,unknown=u,acc=axis['acc'])
def language(d,key):
 raw=d.raw;j=np.full(len(raw['acc']),-1,'i4')
 idx=np.flatnonzero(d.valid);j[d.ids[idx]]=idx
 i=np.repeat(j,np.diff(raw[key+'_start']));keep=i>=0
 bits=raw[key][keep].astype('i4');i=i[keep]
 if key=='pmid':
  assert len(raw[key])==len(raw['years'])
  # Identity of a citation is useful only if specific to a limited set.
  _,col,counts=np.unique(bits,return_inverse=True,return_counts=True)
  col=col.ravel();good=(counts[col]>=2)&(counts[col]<=48)
  val=1./(1.+.03*(int(d.date[:4])-raw['years'][keep][good]).astype('f'))
  i=i[good];bits=col[good];n=len(counts)
 else:
  val=np.ones(len(i),'f');n=65521
 x=sparse.csr_matrix((val,(i,bits)),shape=(N,n),dtype='f')
 assert ((np.diff(x.indptr)>0)<=d.valid).all()
 return x
def basis(d,tag):
 q=d.prior;v=q['groups'];which=q['names']
 x=sparse.csr_matrix((np.ones(len(q['column']),'f'),q['column'],q['pointer']),shape=(N,len(v)))
 return x[:,np.isin(v,[i for i,n in enumerate(which)if n in tag])]
def tfidf(x):
 x=x.copy()
 freq=np.bincount(x.indices,minlength=x.shape[1])
 importance=(np.log((N+1.)/(freq+1.))+.15).astype('f')
 x.data*=importance[x.indices]
 length=np.sqrt(np.asarray(x.multiply(x).sum(axis=1))).ravel()
 x.data/=np.repeat(length.clip(1.e-8),np.diff(x.indptr))
 return x
def shuffle(d):
 # Simultaneous row permutation of all text channels including citations.
 # Self mappings are excluded in every populated exposure bin.
 rng=np.random.default_rng(921128+int(d.date[:4]));mapping=np.arange(N)
 volume=np.diff(d.raw['pmid_start'])[d.ids]
 bins=np.searchsorted([0,1,2,3,5,8,15,30,60,120],volume,side='left')
 for v in np.unique(bins):
  ids=rng.permutation(np.flatnonzero(d.valid&(bins==v)))
  if len(ids)>1:mapping[ids]=np.roll(ids,1)
 assert np.array_equal(d.valid[mapping],d.valid)
 return mapping
def cross(d,rows,test=False):
 a=d.measured;order=shuffle(d)
 def similarity(x,permutation=None):
  if permutation is not None:x=x[permutation]
  return (x[rows]@x[a].T).toarray()
 def build(kind):
  u=np.zeros((len(rows),len(a)),'f')
  for keys,weight in kind:u+=weight*similarity(tfidf(basis(d,keys)))
  return u
 f=A/'full/esm.npy';assert sha(f)==LANG
 e=np.load(f,mmap_mode='r',allow_pickle=False)
 protein=np.zeros((len(rows),len(a)),'f');src=a[d.valid[a]]
 for i,w in [(0,.20),(1,.32),(2,.48)]:
  x=e[:,i].astype('f');m=x[src].mean(0);sd=x[src].std(0).clip(.04)
  x=normal(((x-m)/sd).clip(-6,6))*d.valid[:,None]
  protein+=w*(x[rows]@x[a].T)
  del x
 structured=build([(('family','structural'),.45),(('go_F','category'),.28),(('path','keywords','go_P'),.19),(('go_C',),.08)])
 structured=.48*protein+.52*structured;del protein
 text=np.zeros_like(structured);control=np.zeros_like(structured)
 for k,w in zip(VIEWS,[.31,.10,.10,.31,.18]):
  x=tfidf(language(d,k));text+=w*similarity(x);control+=w*similarity(x,order)
 cita=tfidf(language(d,'pmid'))
 joint=similarity(cita);wrong=similarity(cita,order)
 assert all(np.isfinite(x).all()for x in (structured,text,joint,control,wrong))
 for k,x in [('structured',structured),('language',text),('citation',joint),
             ('fused',.42*structured+.43*text+.15*joint),('deranged',.42*structured+.43*control+.15*wrong)]:
  assert (x[~d.valid[rows]]==0).all()
  yield k,x
def descriptors(d):
 a=d.raw;idx=d.ids;out={}
 counts=a['counts'].astype('f')[idx]
 terms=a['topics'].tolist()
 for j,key in enumerate(['study','latest','role','clinical']):
  for i,term in enumerate(terms):
   out[key+'_'+term]=np.log1p(counts[:,j,i])
  out[key+'_all']=np.log1p(counts[:,j].sum(1))
 for key in VIEWS+('pmid',):out['words_'+key]=np.log1p(np.diff(a[key+'_start'])[idx])
 title=language(d,'pmid')
 for n in (2,8,48):
  q=title.copy();freq=np.bincount(q.indices,minlength=q.shape[1])
  q.data*=(freq[q.indices]<=n)
  out['links_'+str(n)]=np.log1p(np.asarray(q.sum(1)).ravel())
 out['present']=d.valid.astype('f')
 x=np.stack(list(out.values()),axis=1).astype('f');x[~d.valid]=0.
 return x,list(out)
def check(d):
 x,k=descriptors(d);assert x.shape==(N,len(k))and np.isfinite(x).all()
 rows=np.r_[d.measured,d.unknown[:10]]
 for tag,z in cross(d,rows):
  y=z[:len(d.measured)];assert np.max(abs(y-y.T))<1.e-4
  assert np.min(y.diagonal())>=-1.e-5
  stamp('checked',d.date,tag,z.shape,np.mean(y.diagonal()).round(3))
if __name__=='__main__':
 with threadpool_limits(TH):check(data(sys.argv[1]))
