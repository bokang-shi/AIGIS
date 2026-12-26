"""Proteome-wide propagation of admissible ligand evidence, separate from production.
All target embeddings are constructed without reference to query associations.
"""
from pred18 import *
from scipy import sparse
import argparse
def tensor(a,dev='cuda'):
 if torch.is_tensor(a):return a.to(dev)
 return torch.as_tensor(a,device=dev)
def affinity(x,d,keep=None,dev='cuda',center=True):
 x=np.asarray(x,dtype='f').copy()
 m=x[d] if keep is None else x[d][keep[d]]
 if not len(m):return torch.zeros((len(d),len(x)),device=dev)
 if center:x-=m.mean(0)
 if keep is not None:x[~keep]=0
 xx=torch.nn.functional.normalize(tensor(x,dev),dim=1)
 return (xx[d].half()@xx.T.half()).float().clamp(-1,1)
def sparseaff(bank,d,dev):
 mat=sparse.load_npz(A/'full'/(bank+'.npz')).tocsr().astype('f')
 meta=read(A/'full'/(bank+'_meta.npz'),'acc');assert np.array_equal(meta['acc'],axis()['acc'])
 freq=np.array(mat[d].sum(0)).ravel()
 m=mat.multiply(np.log1p(len(d)/(1+freq))).tocsr()
 m=m.multiply(1/np.sqrt(m.multiply(m).sum(1).A).clip(1e-6)).tocsr()
 return tensor((m[d]@m.T).toarray(),dev).clamp(0,1)
def spaces(p,dev,allviews=True):
 d=np.unique(p['target']);D0=A/'full';e=features18()
 e1=affinity(e[:,0],d,dev=dev);e2=affinity(e[:,1],d,dev=dev);e3=affinity(e[:,2],d,dev=dev)
 seq=e1*.25+e2*.40+e3*.35
 seq[torch.arange(len(d)),d]=1.
 yield 'seq',seq
 pf=sparseaff('pfam',d,dev)
 ip=sparseaff('interpro',d,dev)
 domain=.44*pf+.56*ip
 yield 'domain',domain+.035*seq
 if not allviews:return
 z=read(I/'structure/shape.npz')
 assert np.array_equal(z['acc'],axis()['acc'])
 a=z['features'];ok=z['mask'];geom=None
 for w,b in zip([.18,.22,.60],np.split(a,[323,455],axis=1)):
  xx=(b.astype('f')-b[ok].astype('f').mean(0))/(b[ok].astype('f').std(0)+.005)
  G=affinity(xx.clip(-6,6),d,ok,dev,False)*w
  geom=G if geom is None else geom+G
 yield 'structure',geom+.04*seq
 v=read(D0/'embeddings.npz')
 assert np.array_equal(v['acc'],axis()['acc'])
 def blend(keys):
  num=den=0
  for k in keys:
   ok=v['quality'][:,list(v['names']).index(k),1]>0
   a=affinity(v[k],d,ok,dev,False)
   m=tensor(ok,dev);num=num+a;den=den+(m[d,None]&m[None,:]).float()
  return num/(den.clip(min=2))
 go=blend(['ontology_mf','ontology_bp','ontology_cc','reactome','complex'])
 yield 'function',go+.04*seq
 net=blend(['string_experimental','biogrid','string_coexpression'])
 yield 'network',net+.04*seq
 earlier=blend(['before24_mf','before24_bp','before24_cc'])
 yield 'early',earlier+.04*seq
 seqdom=.64*seq+.36*domain
 yield 'seqdom',seqdom
 mixed=.38*seq+.26*domain+.10*geom+.16*go+.10*net
 yield 'multiview',mixed
 yield 'pre24',.45*seq+.29*domain+.09*geom+.17*earlier
 rng=np.random.default_rng(2687)
 # Permute recipient proteins independently of the test labels, retaining donor identity.
 perm=np.arange(p['n']);exclude=np.zeros(p['n'],bool);exclude[d]=1
 perm[~exclude]=rng.permutation(perm[~exclude])
 yield 'scramble',mixed[:,perm]
def load_nn(p,which=0,top=128):
 path=O/'ligands'/p['name']
 ref=groupcheck(p)
 z=[];s=[]
 for row in range(0,len(p['ix']),4096):
  x=read(path/f'b{row:06d}.npz','ref','index','sim')
  assert str(x['ref'])==ref
  z.append(x['index'][:,which,:top]);s.append(x['sim'][:,which,:top])
 return np.concatenate(z),np.concatenate(s)
def response(p,which=0,top=128,temp=14.,balance=.12):
 nn,s=load_nn(p,which,top)
 n=len(s);d,ic=np.unique(p['target'],return_inverse=True);ic=ic.ravel()
 # Same compound and target can be observed in several studies. Average measured event votes.
 rows=p['x'];y=p['label'].astype('f')
 w=np.exp((s-s[:,:1])*temp).astype('f')/np.power(np.arange(top,dtype='f')+1,.28)
 w/=w.sum(1,keepdims=True)
 mat=sparse.csr_matrix((w.ravel(),nn.ravel(),np.arange(0,(n+1)*top,top)),shape=(n,len(p['lig'])))
 joint=rows.astype('i8')*len(d)+ic
 _,ids,ns=np.unique(joint,return_inverse=True,return_counts=True)
 scale=1./ns[ids.ravel()].astype('f')
 density=np.bincount(rows,weights=scale);scale/=density[rows].clip(1)**.5
 degree=np.bincount(ic,weights=scale);scale*=np.power((degree[ic]+5)/25,-balance)
 def votes(y0):
  a=sparse.csr_matrix((scale*y0,(rows,ic)),shape=(len(p['lig']),len(d)))
  return (mat@a).toarray().astype('f')
 pos=votes(y);neg=votes(1-y)
 return pos,neg,s[:,0],d
def hubnorm(u):
 # Center each donor in the recipient space and each recipient in donor space.
 x=u.mean(1,keepdim=True);s=u.std(1,keepdim=True).clamp_min(.085)
 g=u.mean(0,keepdim=True);t=u.std(0,keepdim=True).clamp_min(.085)
 return .5*((u-x)/s+(u-g)/t)
def kernel(u,d,kind):
 if kind=='raw':return torch.expm1(u.clamp(0,.98)*3.8)
 if kind=='local':
  a=hubnorm(u);return (a-1.2).clamp(0,7).pow(2.4)
 if kind=='neighbor':
  a=u.relu().clone();a[torch.arange(len(d)),d]=0
  b=a.topk(8,dim=0).values.mean(0)
  c=a.topk(15,dim=1).values.mean(1)
  v=(2*a-.83*b[None,:]-.75*c[:,None])
  v=(v.clamp(-1,1.5)*5.).exp()
  # Shared test of cross-protein evidence with self-links removed.
  v[torch.arange(len(d)),d]=0
  return v
 raise KeyError(kind)
def runroute(p,device='cuda',short=False):
 name=p['name'];pos,neg,nn,d=response(p);out=O/'route'/name
 paths=[];tab=[];refs={}
 p1,n1,near,_=response(p,1,48,27,.28)
 for key,(u,v) in [('smooth',(pos,neg)),('focus',(p1,n1))]:
  e=tensor(u-.34*v,device)
  refs[key]=(e/(e.abs().amax(1,keepdims=True).clamp_min(.001))).half()
 refs['unsigned']=tensor(pos+neg,device).half()
 # An ID-free fixed permutation breaks exact ties without using test labels.
 tie=tensor(np.random.default_rng(22793).random(p['n'],dtype='f'),device)*2.e-7
 for tag,sim in spaces(p,device):
  kinds=['raw','local','neighbor'] if tag in ('seqdom','multiview','seq')else ['raw']
  for kind in kinds:
   W=kernel(sim,d,kind);norm=W.amax(dim=1).clamp_min(.01)[:,None];W=(W/norm).half()
   for choice in (['smooth','focus','unsigned'] if tag in ('multiview','seq') and kind=='raw' else ['smooth']):
    col=Collector(p,'route_'+tag+'_'+kind+'_'+choice)
    base=refs[choice]
    for a in range(0,len(base),384):
     x=(base[a:a+384]@W).float();x+=tie
     col.add(a,x)
    path,me=col.finish(out,details=True)
    paths.append(path);tab.append(me)
    if short and len(paths)>=2:return
  del sim
 # Label-free feature archive used for calibration and delivery.
 cache=O/'route'/name/'support.npz'
 save(cache,d=d,nearest=nn,near=near,source_sha=groupcheck(p))
 f=F/'route'/(name+'.tsv');table(f,tab)
 done('route_'+name,[f,cache]+paths,**summary(p))
if __name__=='__main__':
 torch.set_float32_matmul_precision('high')
 tasks=[['offaxis','offaxis_c34_clean','offaxis_natural'],['prot0'],['family1'],['offaxis_bdb']]
 for name in (sys.argv[1:]or tasks[SLOT-1]):
  p=panel(name);stamp(summary(p));runroute(p)
