"""Deterministic, label-free low-rank embeddings from source-specific sparse features."""
from feature_core import *
import scipy.linalg as la
from sklearn.utils.extmath import randomized_svd
from time import perf_counter
import sklearn,scipy
def normal(x):
 n=np.asarray(x.power(2).sum(1)).ravel()**.5
 return x.multiply(1/np.where(n>0,n,1)[:,None]).tocsr()
def dense_normal(x):
 n=np.linalg.norm(x,axis=1)
 return np.divide(x,n[:,None],out=np.zeros_like(x),where=n[:,None]>1e-7)
def projection(raw,kind,d,seed):
 x=raw.astype('f').tocsr();x.sort_indices()
 if kind=='incidence':
  # Whole-catalogue label-free frequency statistics. Rows with less evidence retain distinct coverage indicators.
  freq=x.getnnz(axis=0).astype('f')
  idf=np.log((1+x.shape[0])/(1+freq)).astype('f')
  x=normal(x.multiply(idf[None,:]).tocsr())
 elif kind=='graph':
  # Regularise the graph normalisation to avoid the dominance of tiny isolated components.
  deg=np.asarray(x.sum(1)).ravel()
  alpha=np.median(deg[deg>0]).item()*.25
  s=(deg+alpha)**(-.5)
  x=x.multiply(s[:,None]).multiply(s[None,:]).tocsr()
 else:raise ValueError(kind)
 # SVD fitted once on label-free annotations for the entire curated universe, including the eight legacy-only proteins.
 left,sv,right=randomized_svd(x,n_components=d,n_oversamples=32,n_iter=4,power_iteration_normalizer='QR',random_state=seed)
 y=x@right.T
 assert np.isfinite(y).all()and sv.min()>0
 frac=float(np.square(sv,dtype='d').sum()/np.square(x.data,dtype='d').sum())
 z=dense_normal(y/np.sqrt(sv))
 z[raw.getnnz(axis=1)==0]=0.
 assert z.shape==(len(left),d)
 return z,frac
def main():
 r=Registry();inp=[F/'axis.npz',F/'domains.json',F/'functional.json',F/'networks.json']
 out=[];full={};supp={};measures={};metadata=[];tags=[];t0=perf_counter()
 sources=['pfam','interpro','ontology_mf','ontology_bp','ontology_cc','reactome','complex','physical','biogrid','string_coexpression','string_experimental','exp_mf','exp_bp','exp_cc','before24_mf','before24_bp','before24_cc','biogrid_low']
 width=[192,192,128,128,96,96,80,128,128,128,128,80,96,64,80,96,64,96]
 for j,(tag,d) in enumerate(zip(sources,width)):
  ts=perf_counter()
  if tag in ['pfam','interpro']:
   paths=[F/(tag+'.npz'),F/('legacy_'+tag+'.npz')]
   x=sp.vstack([sp.load_npz(paths[0]),sp.load_npz(paths[1])[~r.axes['legacy_reviewed']]],format='csr')
   kind='incidence'
  else:
   paths=[E/(tag+s+'.npz')for s in ('','_supplement','_meta')]
   x=restore(tag)
   kind='graph' if bool(read(paths[2],'graph')['graph'])else 'incidence'
  inp.extend(paths);assert x.shape[0]==len(r.ids)
  a,frac=projection(x,kind,d,18319+j)
  counts=x.getnnz(axis=1);mask=counts>0
  meaningful=(np.linalg.norm(a,axis=1)>.99)
  mass=np.asarray(x.sum(1)).ravel()
  assert not (meaningful&~mask).any()
  full[tag]=a[:r.n].astype('f2');supp[tag]=a[r.forward].astype('f2')
  measures[tag]=np.column_stack([mask,meaningful,np.log1p(counts),np.log1p(mass)]).astype('f')
  tags.append(tag)
  metadata.append(dict(name=tag,kind=kind,columns=x.shape[1],dim=d,seed=18319+j,observed=int(mask[:r.n].sum()),represented=int(meaningful[:r.n].sum()),variance_energy=frac,elapsed=perf_counter()-ts))
  print(tag,'d',d,'represented',meaningful[:r.n].sum(),'energy',round(frac,4),'elapsed',round(perf_counter()-t0,1),flush=True)
  del x,a
 quality=np.stack([measures[k]for k in tags],1)
 ad=dict(axis_sha256=r.axes['axis_sha256'],names=np.asarray(tags),quality_columns=np.asarray(['source_present','vector_available','log1p_count','log1p_mass']))
 for name,mat,rows,ids in [('embeddings',full,np.arange(r.n),r.acc),('legacy_embeddings',supp,r.forward,r.legacy)]:
  p=F/(name+'.npz');out.append(p);npz(p,**ad,**mat,quality=quality[rows],acc=np.array(ids))
 p=F/'embedding_coverage.tsv';out.append(p);table(p,metadata)
 final('full/embeddings',[W/'embeddings.py',W/'feature_core.py'],inp,out,axis_sha256=str(r.axes['axis_sha256']),properties=metadata,normalisation='Incidence raw weight times log((1 + number proteins)/(1 + column occurrence)); row L2. Adjacency scales both endpoints by inverse square root of degree plus one quarter of median nonzero degree. Sources transformed by randomized SVD. Multiply sparse observations by V, divide by sqrt(singular value), L2 normalize. All-zero vectors correspond to insufficient feature information. Quality columns disambiguate.',versions=dict(scipy=scipy.__version__,sklearn=sklearn.__version__),caution='No ligand labels or splits observed. Catalogue-transductive, contemporary annotation. Include source-specific controls. Historical and publication context can be confounded.')
if __name__=='__main__':main()
