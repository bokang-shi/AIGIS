"""Prototype-safe sparse feature I/O. Every table is explicitly ordered and indexed."""
from core import *
import scipy.sparse as sp
from collections import defaultdict,Counter
F=Z/'full';E=F/'evidence';E.mkdir(exist_ok=True)
def matrix_write(p,x):
 x=sp.csr_matrix(x,dtype=np.float32);x.eliminate_zeros();x.sort_indices()
 assert x.has_canonical_format and np.isfinite(x.data).all()
 with tmp(p).open('wb')as f:sp.save_npz(f,x)
 tmp(p).replace(p)
def verify_source(p):
 m=p.with_name(p.name+'.download.json');rec=json.loads(m.read_bytes());assert rec['sha256']==sha(p)
 return dict(source=p.name,url=rec['url'],release=rec['release'],license=rec.get('license',''),license_url=rec.get('license_url',''))
class Registry:
 def __init__(self):
  self.axes=read(F/'axis.npz')
  self.acc=list(self.axes['acc']);self.legacy=list(self.axes['legacy_acc']);self.n=len(self.acc)
  self.ids=self.acc+[k for k,g in zip(self.legacy,self.axes['legacy_reviewed'])if not g]
  self.idx={k:i for i,k in enumerate(self.ids)};self.nall=len(self.ids)
  assert self.n==20429 and len(self.idx)==self.nall==20437
  self.forward=np.asarray([self.idx[k]for k in self.legacy],'i4')
  self.out=[];self.src=[F/'axis.npz',F/'aliases.tsv',F/'uniprot_annotations.tsv']
  self.aliases={r['alias']:r['acc']for r in tsv(F/'aliases.tsv')if int(r['possible_parents'])==1 and r['acc']in self.idx}
  self.summary=[];self.version={}
 def raw(self,p):
  self.src.extend([p,p.with_name(p.name+'.download.json')]);self.version[p.name]=verify_source(p);return p
 def emit(self,name,x,columns,role,square=False):
  x=sp.csr_matrix(x,dtype='f');x.sum_duplicates();x.eliminate_zeros();x.sort_indices()
  assert x.shape==(self.nall,len(columns)) and np.isfinite(x.data).all() and np.all(x.data>=0)
  if square:
   assert (x!=x.T).nnz==0 and not x.diagonal().any()
  full=x[:self.n,:self.n] if square else x[:self.n]
  aux=x[self.n:,:] if square else x[self.n:]
  assert not square or full.shape==(self.n,self.n)
  p=E/(name+'.npz');q=E/(name+'_supplement.npz');s=E/(name+'_meta.npz')
  matrix_write(p,full);matrix_write(q,aux);self.out.extend([p,q,s])
  cov=full.getnnz(axis=1).astype('i4')
  npz(s,axis_sha256=self.axes['axis_sha256'],names=np.asarray(columns[:self.n] if square else columns),supplement=np.asarray(self.ids[self.n:]),present=cov>0,count=cov,role=np.asarray(role),graph=np.asarray(square))
  assigned=cov>0
  n=dict(name=name,targets=self.n,columns=full.shape[1],entries=full.nnz,observed=int(assigned.sum()),off_axis=int((assigned&(self.axes['t']<0)).sum()),appended=int(assigned[20327:].sum()),legacy=int((x.getnnz(axis=1)[self.forward]>0).sum()),role=role)
  self.summary.append(n);print(name,n['columns'],n['entries'],n['observed'],n['off_axis'],n['appended'],flush=True)
 def features(self,name,x,role):
  cols=sorted(set(c for row in x.values()for c in row))
  ix={k:i for i,k in enumerate(cols)}
  ind=[];ptr=[0];data=[]
  for k in self.ids:
   for c,v in sorted(x.get(k,{}).items()):
    ind.append(ix[c]);data.append(v)
   ptr.append(len(data))
  mat=sp.csr_matrix((np.asarray(data,'f'),np.asarray(ind,'i4'),np.asarray(ptr,'i4')),shape=(self.nall,len(cols)))
  self.emit(name,mat,cols,role)
 def record(self,name,extra):
  p=F/(name+'_coverage.tsv');table(p,self.summary);self.out.append(p)
  final('full/'+name,[W/'feature_core.py',W/(name+'.py')],self.src,self.out,axis_sha256=str(self.axes['axis_sha256']),versions=self.version,**extra)
def restore(name):
 p=sp.load_npz(E/(name+'.npz'));e=sp.load_npz(E/(name+'_supplement.npz'))
 if e.shape[1]==p.shape[1]:return sp.vstack([p,e],format='csr')
 assert e.shape==(8,20437) and p.shape==(20429,20429)
 return sp.vstack([sp.hstack([p,e[:,:20429].T]),e],format='csr')

