"""Pairwise biological evidence for a receptor-to-receptor operator.

No assay, receptor accession, annotation outcome, study frequency, label or
evaluation class enters a learnable edge. Fixed protein similarities and
their missingness are computed once. All unannotated receptors remain valid.
"""
from episodic18 import *
from collections import OrderedDict

class LinkSpace:
 def __init__(self,device='cuda',modes=('sequence','regional','early','semantic','geometry')):
  f=A/'full';self.modes=list(modes);self.dev=device;self.data=OrderedDict();self.raw={};self.sources={}
  self.sparse={}
  self.seq=np.log(axis()['length'].astype('f'));self.n=len(self.seq)
  def file(path):
   self.sources[path.relative_to(I).as_posix()]=sha(path)
   return path
  def check(key,z):
   if key in z:
    assert (str(z[key])==str(axis()[key])) if key=='axis_sha256' else np.array_equal(z[key],axis()[key])
  def matrix(tag,view,a,ok=None,center=True,standardize=False):
   ok0=np.ones(a.shape[:-1],bool) if ok is None else np.asarray(ok,bool)
   assert len(a)==self.n and a.shape[:-1]==ok0.shape
   # Standardize across the reviewed proteome, independent of assay visibility.
   x=torch.as_tensor(np.asarray(a,dtype='f'),device=device)
   mask=torch.as_tensor(ok0,device=device)
   if center:
    observed=x[mask];mu=observed.mean(0)
    x=x-mu
    if standardize:x=(x/(observed.std(0)+.01)).clamp(-6,6)
   x=torch.nn.functional.normalize(x,p=2.,dim=-1)
   x=torch.where(mask[...,None],x,0.)
   assert torch.isfinite(x).all()
   self.data[tag]=(view,x.half(),mask)
  e=features18()
  file(f/'esm.npy')
  for i,k in enumerate([16,24,33]):matrix('seq_'+str(k),'sequence',e[:,i])
  for bank in ('pfam','interpro'):
   z=read(file(f/(bank+'_meta.npz')),'acc');check('acc',z)
   B=sparse.load_npz(file(f/(bank+'.npz'))).tocsr().astype('f')
   B.data.fill(1.)
   # Cosine with rare domains weighted more highly. No counts from the assay bank.
   w=np.log1p(B.shape[0]/(2.+B.getnnz(0))).astype('f')
   X=B.multiply(w).tocsr()
   self.sparse[bank]=X.multiply(1/np.sqrt(X.multiply(X).sum(1).A).clip(1e-6)).tocsr()
  if 'regional'in modes:
   z=read(file(f/'esm_regions.npz'));check('axis_sha256',z)
   dom=np.load(file(f/'esm_domain.npy'),mmap_mode='r')
   matrix('domain_pool','regional',dom[:,2],z['domain_mask'])
   for a,k in [('segments','segment'),('quartiles','quarter')]:
    data=np.load(file(f/('esm_'+a+'.npy')),mmap_mode='r')
    matrix(k,'regional',data,z[k+'_mask'])
   m=read(file(f/'esm_cavity.npz'));check('axis_sha256',m)
   for k,group in [('cavity','cavity'),('cavity_control','control')]:
    matrix(k,group,np.load(file(f/('esm_'+k+'.npy')),mmap_mode='r'),m['mask'])
  if 'geometry'in modes:
   z=read(file(I/'structure/shape.npz'));check('acc',z)
   for j,a in enumerate(np.split(z['features'],[323,455],axis=1)):
    matrix('shape'+str(j),'geometry',a,z['mask'],True,True)
   cv=read(file(I/'structure/cavity.npz'));check('acc',cv);check('axis_sha256',cv)
   matrix('void_geometry','geometry',cv['features'],cv['mask'],True,True)
   frame=read(file(A/'geometry/fold.npz'));check('acc',frame);check('axis_sha256',frame)
   for key in ('features','control'):
    group='frame'if key=='features'else 'frame_control'
    for i,u in enumerate(np.split(frame[key],2,axis=1)):
     matrix('frames_'+str(i)+'_'+key,group,u,frame['mask'],True,False)
  if 'early'in modes or 'semantic'in modes:
   z=read(file(f/'embeddings.npz'));check('acc',z)
   for k in ['before24_mf','before24_bp','before24_cc','ontology_mf','ontology_bp','ontology_cc','reactome','complex','physical','string_coexpression','string_experimental','biogrid']:
    grp='early'if k.startswith('before24')else 'semantic'
    if grp in modes:
     mask=z['quality'][:,list(z['names']).index(k),1]>0
     matrix(k,grp,z[k],mask,False)
  self.identity=hashlib.sha256(json.dumps(self.sources,sort_keys=True).encode()).hexdigest()
  self.names=None
 @torch.no_grad()
 def block(self,ix,jx):
  dev=self.dev
  i=torch.as_tensor(ix,device=dev,dtype=torch.long);j=torch.as_tensor(jx,device=dev,dtype=torch.long)
  b=OrderedDict()
  def reg(group,k,a):b[group+':'+k]=a.to(device=dev,dtype=torch.float16)
  gap=self.seq[ix,None]-self.seq[None,jx]
  reg('sequence','length_ratio',torch.as_tensor(np.exp(-np.abs(gap))))
  for k,bk in self.sparse.items():
   X=bk[ix];Y=bk[jx];v=(X@Y.T).toarray()
   reg('domains',k,torch.from_numpy(v.clip(0,1)))
   reg('domains',k+'_observed',torch.from_numpy((X.getnnz(1)>0)[:,None]&(Y.getnnz(1)>0)[None,:]))
  for tag,(group,x,valid) in self.data.items():
   u=x.index_select(0,i);v=x.index_select(0,j)
   l=valid.index_select(0,i);r=valid.index_select(0,j)
   if x.ndim==2:
    z=(u@v.T).clamp(-1,1)
    reg(group,tag,z)
    if group!='sequence':reg(group,tag+'_observed',l[:,None]&r[None,:])
   else:
    n=u.shape[1];m=v.shape[1];presence=l.any(1)[:,None]&r.any(1)[None,:]
    # Match all slots in both directions. Zero represents a missing link
    # only when the separate co-coverage feature is also zero.
    z=(u.flatten(0,1)@v.flatten(0,1).T).view(len(i),n,len(j),m)
    z.masked_fill_(~r[None,None,:,:],-3.)
    z.masked_fill_(~l[:,:,None,None],-3.)
    best=z.amax((1,3));left=z.amax(3).float();right=z.amax(1).float()
    aggregate=.5*((left*l[:,:,None]).sum(1)/l.sum(1)[:,None].clamp_min(1)+(right*r[None,:,:]).sum(2)/r.sum(1)[None,:].clamp_min(1))
    reg(group,tag+'_best',best.masked_fill(~presence,0).clamp(-1,1))
    reg(group,tag+'_bidirectional',aggregate.masked_fill(~presence,0).clamp(-1,1))
    reg(group,tag+'_observed',presence)
  if self.names is None:self.names=list(b)
  assert list(b)==self.names
  return torch.stack(list(b.values()),2)
 @torch.no_grad()
 def edges(self,d,rec,step=448):
  for j in range(0,len(rec),step):yield j,self.block(d,rec[j:j+step])
 def matrix(self,d,rec):
  return torch.cat([x for j,x in self.edges(d,rec)],1)
def chosen_features(names,view):
 groups={'sequence':{'sequence'},'domain':{'sequence','domains'},'structure':{'sequence','regional','geometry','cavity'},
 'regional':{'sequence','domains','regional','geometry'},'dated':{'sequence','domains','regional','geometry','early','cavity'},
 'control':{'sequence','domains','regional','geometry','early','control'},
 'annotation':{'sequence','domains','early','semantic'},
 'full':{'sequence','domains','regional','geometry','early','semantic','cavity'},
 'no_local':{'sequence','domains','early','semantic','geometry'},
 'full_control':{'sequence','domains','regional','geometry','early','semantic','control'},
 'structural':{'sequence','domains','regional','geometry','early','cavity','frame'},
 'matched':{'sequence','domains','regional','geometry','early','control','frame_control'},
 'complete':{'sequence','domains','regional','geometry','early','semantic','cavity','frame'},
 'complete_control':{'sequence','domains','regional','geometry','early','semantic','control','frame_control'}}
 cols=[i for i,k in enumerate(names)if k.split(':')[0]in groups[view]]
 assert groups[view]=={names[i].split(':')[0] for i in cols}
 return cols
if __name__=='__main__':
 import time
 start=time.time()
 torch.set_num_threads(TH)
 model=LinkSpace(sys.argv[1]if len(sys.argv)>1 else 'cuda')
 d=np.unique(selected('common')[0]['target'])
 R0=np.arange(0,len(axis()['acc']),117)
 e=model.matrix(d[:96],np.r_[d[:96],R0])
 assert torch.allclose(e[:,:96],e[:,:96].transpose(0,1),atol=.003)
 assert torch.isfinite(e).all()
 print(len(model.names),e.shape,model.identity,'diagonal',float(e[0,0,1]),'sec',round(time.time()-start,2))
 print({v:len(chosen_features(model.names,v))for v in ('sequence','control','domain','full','dated','regional','annotation','structure')})
