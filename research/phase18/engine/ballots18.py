"""Chemical retrieval, direct support and same-document co-assay alignment.

Use the exact publication-vetoed event bank. Unknowns may compete for
retrieval, but only a measured sign contributes to sign calibration.
"""
from registration18 import *
from pathvotes18 import external,identity,FEATURES
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import argparse
HELD=('prot0','family1')
EXTERNAL=('supported_late','offaxis','offaxis_c34_clean','offaxis_natural','offaxis_bdb')
PANELS=HELD+EXTERNAL
def challenge(name):
 p=query_panel(name)
 return supported18.prediction_view(p)if name=='supported_late'else p
def role(name):
 return name if name in HELD else ('bdb'if name=='offaxis_bdb'else'common')
def tags(p):
 return dict(panel=p['name'],axis=str(axis()['axis_sha256']),source=groupcheck(p),fit=identity(p),bank=role(p['name']))
def cases(p):
 if p['name']not in HELD:raise ValueError('Calibration is restricted to development held cohorts')
 name=p['name']
 gate=I/'evaluation'/(name+'_held.npz')
 s=read(gate,'ix','source_sha','report_doc','report_pair','doc_id','q','scaffold_group','conn_group')
 z=read(I/'evaluation'/(name+'_coassay.npz'))
 assert str(z['axis_sha256'])==str(axis()['axis_sha256']) and str(z['panel_sha256'])==sha(gate) and str(z['source_sha'])==str(s['source_sha'])
 assert np.array_equal(s['ix'][p['query_origin']],p['ix'])
 assert z['same_study'].all()and np.isin(z['t'],p['target']).all()
 orig=p['query_origin'];reverse=np.full(len(s['ix']),-1,'i4');reverse[orig]=np.arange(len(orig))
 keep=reverse[z['q']]>=0
 known=dict(q=reverse[z['q'][keep]],t=z['t'][keep],y=z['y'][keep])
 assert np.isin(known['y'],[0,1]).all()
 assert not np.intersect1d(known['t'],p['t']).size
 # Original report IDs, shared across held challenges.
 r=read(I/'evaluation/publication_guard18.npz','conservative_'+name+'_report_keep')
 mask=r['conservative_'+name+'_report_keep']
 mask=mask & (reverse[s['q'][s['report_pair']]]>=0)
 q=reverse[s['q'][s['report_pair'][mask]]]
 assert q.min()>=0
 docs=s['doc_id'][s['report_doc'][mask]]
 return known,dict(q=q,docs=docs)
def splits():
 assert SCOPE=='publication'
 # All queries with any common molecule, nonempty scaffold or document
 # are in the same component across both challenges.
 d=read(B/'study.npz','ids')
 ids=read(I/'evaluation/donor_keys.npz','conn','scaffold','neutral','hfp')
 groups=[];contacts=[];neutrals=[];fingerprints=[];names=[];q=[];doc=[];n=0
 for name in HELD:
  p=challenge(name);k,r=cases(p)
  rows=d['ids'][p['ix']]
  c=ids['conn'][rows];s=ids['scaffold'][rows];sc=np.where(s==b'',c,s)
  assert (sc!=b'').all()
  groups.append(sc);contacts.append(c);neutrals.append(ids['neutral'][rows]);fingerprints.append(ids['hfp'][rows]);names.append(np.full(len(rows),name))
  q.append(n+r['q']);doc.append(r['docs']);n+=len(rows)
 block=[];indices=[];x0=np.arange(n)
 for x,y in ((x0,np.concatenate(groups)),(np.tile(x0,2),np.concatenate(contacts+neutrals)),(x0,np.concatenate(fingerprints)),(np.concatenate(q),np.concatenate(doc))):
  if y.dtype.kind=='S':
   ok=y!=b'';x=x[ok];y=y[ok]
  key,rev=np.unique(y,return_inverse=True);rev=rev.ravel()
  block.append(csr_matrix((np.ones(len(x),bool),(x,rev)),shape=(n,len(key))))
  indices.append((x,rev))
 from scipy.sparse import hstack,bmat
 X=hstack(block,format='csr')
 g=bmat([[None,X],[X.T,None]],format='csr')
 count,comp=connected_components(g,directed=False);comp=comp[:n]
 sizes=np.bincount(comp);rng=np.random.default_rng(21137)
 perm=np.lexsort((rng.random(len(sizes)),-sizes))
 use=np.zeros(len(sizes),np.int32);names=np.concatenate(names)
 pop=np.column_stack([np.bincount(comp[names==k],minlength=len(sizes))for k in HELD])
 mass=np.zeros((5,2));target=pop.sum(0)/5
 for j in perm:
  if not sizes[j]:continue
  k=(((mass+pop[j])/target)**2-(mass/target)**2).sum(1).argmin()
  use[j]=k;mass[k]+=pop[j]
 fold=use[comp]
 for x,key in indices:
  z=np.argsort(key);same=np.diff(key[z])==0
  assert (np.diff(fold[x[z]])[same]==0).all()
 counts={name:np.bincount(fold[names==name],minlength=5).tolist()for name in HELD}
 stamp('study + scaffold components',count,'maximum',int(sizes.max()),'by fold',counts)
 file=O/'admission/folds_v2.npz'
 save(file,**{k:fold[names==k]for k in HELD},**{k+'_group':comp[names==k]for k in HELD})
 done('admission_folds_v2',[file],sizes=counts,max_component=int(sizes.max()),groups=count,seed=21137,
  panels={k:tags(challenge(k))for k in HELD},chemistry=sha(I/'evaluation/donor_keys.npz'))
def prepare(name):
 assert SCOPE=='publication'
 t0=time.time();p=challenge(name)
 v=verified('ligands_'+name)
 assert v['source_sha']==groupcheck(p)
 q=O/'admission'/('chem_'+name+'.npz')
 key='chemistry_'+name
 if q.is_file()and(J/(key+'.json')).exists():
  assert verified(key)['source']==groupcheck(p);return
 indices,features=external(p)
 d=np.unique(p['target']);ids=d[indices].astype('i4')
 assert np.isfinite(features).all()and np.all(features[:,0,0]>0.)
 save(q,ids=ids,features=features,keys=FEATURES,**tags(p))
 done(key,[q],**tags(p),event_veto=sha(I/'evaluation/publication_guard18.npz'),
    source_journal=sha(J/('ligands_'+name+'.json')),seconds=time.time()-t0)
def read_chem(p):
 path=O/'admission'/('chem_'+p['name']+'.npz')
 key='chemistry_'+p['name']
 assert sha(path)==load(J/(key+'.json'))['files'][str(path.relative_to(R))]
 g=read(path)
 for k,v in tags(p).items():assert str(g[k])==v
 assert g['keys'].tolist()==FEATURES
 return g
if __name__=='__main__':
 for n in (sys.argv[1:]or ['folds',*PANELS]):
  if n=='folds':splits()
  else:prepare(n)
