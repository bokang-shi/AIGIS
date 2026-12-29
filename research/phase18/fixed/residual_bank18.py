"""Outcome-blind kernels and rolling historical forecasts for a later GP.

Only chemistry, fixed receptor eligibility, fold identities and historically
trained probabilities enter. The original 72 nominations are cut off BEFORE
reading a score into the bank. No input statistics depend on the query set.
"""
from bench import *
from series_paths18 import digest,compressed
from threadpoolctl import threadpool_limits
import argparse,gc
HOME=OUT/'residual'
STORE=MODELS/'residual'
SCRATCH=(Path(os.environ['SCR'])/'fixed'if ON_CX3 else OUT/'demo')/'residual_v2'
INITIAL='cacd6911699e5df9ea761e37f2a107e01e5c3e9f791c51b211841853596e77b1'
MISSING=(2225,8824,11501,17397)
FIXED=RUN/'inputs/fixed'if ON_CX3 else B
OLDER=OUT/'series/original'
PREVIOUS=OLDER/'heads'
THEN=REPORT if ON_CX3 else B.parent/'remote/reports/fixed'
CHEMICAL=(Path(os.environ['WORK'])/'phase17/input'if ON_CX3 else G)/'development.npz'
ORIGINAL=(FIXED if ON_CX3 else B/'series')/'series_original.npz'
LATER=BANK/'bank_later.npz'
DIRECTION=(FIXED if ON_CX3 else B/'direction')/'direction18.npz'
BASE=HOME/'historical.npz'
TRACE=REPORT/'residual_history.json'
K=128
RULES=('active','observed','conditional')
PINS={
 'development.npz':'4417ff744e955ff87bdcc1278ba3712f1523ce21fb6edd11b6dbf36d0a8bca59',
 'series_original.npz':'53ec1b207b6bfb2b36a02c5bc8b576759719dbe1a79217fd91bb452c2166793e',
 'bank_later.npz':'68c28d3e774189114bcfb035dc360b59498064456e43e29169179b58ee643b73',
 'direction18.npz':'e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3',
 'series_original_prior_active':'7a87e7bdd4416dcc79315967df180d9205be8631aa27c2019961cd5a7c4554dc',
 'series_original_prior_observed':'0048b66c92fa2e16c17fa15df11650a98f7866aae388e2a80794286ab31f5f0b',
 'series_original_prior_conditional':'d0bc5844e41c9695f23528fe373f13c6034594af18ccf64b15b6003b7ee0a283',
 'series_original_roles_6':'00bc59b6de288af4ef40ea077c3a2d0b784a25813fe9fc512a147ce26ba48b55',
 'atom_registration':'c94f71edd070420fd668a5bb084bd876f0d3130ecafe516e52fef2d90e23a8d8'}
CHANNELS=('molecule','historical')
def path(tag):return SCRATCH/(tag+'.npy')
def signed(stem):
 f=THEN/(stem+'.json');assert sha(f)==PINS[stem]
 return json.loads(f.read_text())
def provenance():
 for p in (CHEMICAL,ORIGINAL,LATER,DIRECTION):assert sha(p)==PINS[p.name],str(p)
 data=signed('series_original_roles_6');spec=data['band']
 assert spec['test_ligands']==N and spec['donor_ligands']==481044 and spec['train_rows']==850278
 assert spec['historical_evaluation_rows']==0 and not spec['dates_enforced']
 assert spec['spec']=='original_cp'and data['singleton_matches']>0
 files={}
 for name in RULES:
  item=signed('series_original_prior_'+name);cfg=item['registration']
  assert item['signature']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
  assert cfg['role']=='original'and cfg['task']==name and cfg['training']==[1,2,3,4]and cfg['score']==[6]
  for field,script in [('worker','series_trees18'),('labels','series_targets18'),('directories','series_locations18')]:
   assert cfg[field]==sha(HERE/(script+'.py'))
  assert set(cfg['parent'])==set('1234')
  for slot,pin in cfg['parent'].items():
   p=THEN/f'series_original_roles_{slot}.json'
   if ON_CX3 or p.is_file():assert sha(p)==pin
  files[name]=item
 return data,files
def priors(cards):
 data,files=cards
 path=OLDER/'roles/6/slates.npz'
 assert sha(path)==data['files'][path.name]
 s=read(path,'ids','query','eligible')
 np.testing.assert_array_equal(s['query'],np.arange(N)+481044)
 assert s['ids'].shape==(N,K+72)
 ids=s['ids'][:,:K].copy()
 validate(ids,s['eligible'],pad=True)
 assert (ids>=0).sum(1).min()>0
 rows={}
 for tag,info in files.items():
  file=PREVIOUS/f'prior_{tag}_6.npz'
  assert sha(file)==info['files'][file.name]
  d=read(file,'scores','receipt','ids_digest')
  assert d['receipt'].item()==PINS['series_original_roles_6']and d['ids_digest'].item()==digest(s['ids'])
  assert d['scores'].shape==s['ids'].shape
  rows[tag]=d['scores'][:,:K].copy()
 return ids,probabilities(ids,rows),s['eligible']
def probabilities(ids,rows):
 # Direct active prediction and the report x conditional factorization
 # carry equal weight. The remainder of the latter is a weak report.
 direct,reported,conditional=(expit(rows[n].astype('d'))for n in RULES)
 active=.5*(direct+reported*conditional)
 weak=.5*(reported*(1.-conditional)+np.maximum(reported-direct,0.))
 scores=np.stack((active,weak),axis=-1)
 scores[ids<0]=0.
 assert np.isfinite(scores).all()and scores.min()>=0 and scores.sum(2).max()<=1.+1.e-10
 return scores.astype('f')
def chemistry():
 d=read(CHEMICAL,'packed','graph','language','eligible','fold','group')
 v=read(LATER,'ok','fold','groups')
 for x,y in [('eligible','ok'),('fold','fold'),('group','groups')]:np.testing.assert_array_equal(d[x],v[y])
 assert len(np.unique(np.column_stack((d['fold'],d['group'])),axis=0))==len(np.unique(d['group']))
 np.testing.assert_array_equal(read(DIRECTION,'fp')['fp'],d['packed'])
 assert d['packed'].shape==(N,5,256) and d['eligible'].sum()==2117
 assert d['graph'].shape==(N,2048)and d['language'].shape==(N,768)
 for k,wanted in [('graph',()),('language',MISSING)]:
  features=d[k]
  n=np.linalg.norm(features,axis=1)
  assert np.isfinite(features).all()and np.isfinite(n).all()
  np.testing.assert_array_equal(np.flatnonzero(n<=1.e-9),wanted)
  assert not np.any(features[n<=1.e-9])
 return d
def memberships(d):
 from rdkit import Chem,rdBase
 from rdkit.Chem.MolStandardize.rdMolStandardize import Uncharger
 a=read(ORIGINAL,'smiles_bytes','smiles_offset','fold','group')
 for key in ('fold','group'):np.testing.assert_array_equal(d[key],a[key])
 raw=a['smiles_bytes'].tobytes();pos=a['smiles_offset']
 forms=[];conv=Uncharger()
 with rdBase.BlockLogs():
  for j in range(N):
   mol=Chem.MolFromSmiles(raw[pos[j]:pos[j+1]].decode('utf8'))
   assert mol is not None
   keys=[Chem.MolToInchiKey(m)for m in (mol,conv.uncharge(mol))]
   assert all(len(k)==27 for k in keys)
   forms.append((keys[0][:14],keys[1][:14],hashlib.sha256(d['packed'][j,0]).hexdigest()))
 keys=np.array(forms)
 # Join raw and neutral identities as well as R2 fingerprints transitively.
 from scipy.sparse import csr_matrix
 from scipy.sparse.csgraph import connected_components
 nm,link=np.unique(keys,return_inverse=True)
 x=csr_matrix((np.ones(keys.size,'i4'),(np.repeat(np.arange(N),3),link.ravel())),shape=(N,len(nm)))
 n,clusters=connected_components(x@x.T,directed=False)
 distinct=np.unique(np.column_stack((clusters,d['fold'])),axis=0)
 across=np.bincount(distinct[:,0],minlength=n)>1
 # Ineligible for all donor roles. Retaining them as recipients avoids
 # defining the experiment by held responses or preferential difficulty.
 return clusters,across[clusters]
def clean():
 cert=signed('atom_registration')
 assert cert['outcomes']==0
 p=OUT/'atom/partners.npz'
 assert sha(p)==cert['files'][p.name]
 v=read(p,'guard')['guard'];assert v.shape==(N,2)and v.sum()==1
 return ~v.any(1)

def norm(x):
 x=np.asarray(x,'f');n=np.linalg.norm(x,axis=1,keepdims=True)
 assert (n>1.e-9).all()and np.isfinite(x).all()
 return x/n
def language(x):
 # Missing text has no feature map. A zero right here is NOT a query
 # representing the absence of text. The gate below eliminates the whole
 # RBF term for every pair with either member missing.
 x=np.asarray(x,'f');n=np.linalg.norm(x,axis=1,keepdims=True)
 assert np.isfinite(x).all()and np.isfinite(n).all()
 ok=n>1.e-9
 assert not np.any(x[~ok[:,0]])
 return np.divide(x,n,out=np.zeros_like(x),where=ok),ok
def signals(ids,p):
 valid=ids>=0
 a=np.zeros((len(ids),2,TGT),dtype='f')
 q,j=np.where(valid);t=ids[q,j]
 a[q,:,t]=p[q,j]
 return norm(np.sqrt(a).reshape(len(ids),-1))
def molecule(d,g,h):
 # Each factor uses only its two arguments. Positive sums and squares of
 # positive semidefinite similarities preserve a valid covariance.
 total=0.
 for k,weight in enumerate((.31,.12,.24,.23,.10)):
  x=np.unpackbits(d['packed'][g,k],axis=-1).astype('f')
  y=np.unpackbits(d['packed'][h,k],axis=-1).astype('f')
  ip=x@y.T;union=x.sum(1)[:,None]+y.sum(1)[None,:]-ip
  s=np.divide(ip,union,out=np.ones_like(ip),where=union>0)
  total+=weight*(.60*s+.40*s*s)
 # Fixed bandwidths on normalized pretrained molecular descriptors.
 a,b=(norm(d['graph'][index])for index in (g,h))
 (u,x),(v,y)=(language(d['language'][index])for index in (g,h))
 # Diagonal normalization of the concatenated feature map. Congruence
 # preserves positive semidefiniteness and unit diagonal with no invented
 # missing-missing similarity or information from other molecules.
 raw=.52*total+.28*np.exp(5.75*(a@b.T-1.))+.20*np.exp(10.5*(u@v.T-1.))*(x&y.T)
 if x.all()and y.all():return raw
 return raw/np.sqrt(np.where(x,1.,.8).astype('f')*np.where(y.T,1.,.8).astype('f'))
def kernels(d,ids,prob,folder):
 n=len(ids);files=[];moments={}
 folder.mkdir(exist_ok=True,parents=True)
 scale=signals(ids,prob)
 mats={name:np.lib.format.open_memmap(folder/(name+'.npy'),mode='w+',dtype='f',shape=(n,n))for name in CHANNELS}
 step=min(2048,max(128,n//4))
 for j in range(0,n,step):
  g=slice(j,j+step)
  for k in range(0,j+1,step):
   h=slice(k,k+step)
   a=molecule(d,g,h);b=scale[g]@scale[h].T
   for name,sim in zip(CHANNELS,(a,b)):
    if j==k:
     assert np.max(np.abs(np.diag(sim)-1.))<1.e-4
     sim=(sim+sim.T)*.5
     np.fill_diagonal(sim,1.)
    assert np.isfinite(sim).all()and sim.min()>=0. and sim.max()<1.0001
    mats[name][g,h]=sim;mats[name][h,g]=sim.T
  log('completed exact kernel blocks',min(n,j+step),n)
 test=np.array([n-1,0,n//2,13,39,7,13]);idx=np.array([14,n-2,7,0,n//2,128])
 independent=signals(ids[test],prob[test])@signals(ids[idx],prob[idx]).T
 for tag,y in zip(CHANNELS,(molecule(d,test,idx),independent)):
  z=mats[tag];z.flush()
  xx=z[np.ix_(test,idx)]
  np.testing.assert_allclose(xx,y,rtol=2.e-5,atol=2.e-5)
  np.testing.assert_array_equal(z[np.ix_(idx,test)].T,xx)
  block=z[:192,:192]
  lam=float(np.linalg.eigvalsh(block.astype('d')).min())
  assert lam>=-5.e-5
  moments[tag]=dict(minimum_eigenvalue_192=lam,expected_shape=[n,n],query_test=float(np.abs(xx-y).max()),
    source=sha(Path(z.filename)),subset_mean=float(block.mean()))
 return moments
def run():
 assert ON_CX3
 t=time.time();cards=provenance();d=chemistry()
 good=clean();g,guard=memberships(d)
 allowed=good&~guard
 assert allowed.sum()>N-.1*N
 ids,score,valid=priors(cards)
 np.testing.assert_array_equal(d['eligible'],valid)
 # Unusable historical identities still get kernel diagonals, but never
 # enter donor folds or receive the experimental decision.
 info=kernels(d,ids,score,SCRATCH)
 f=compressed(BASE,roster=ids,forecasts=score,fold=d['fold'],groups=d['group'],ok=valid,chemistry=g,
   different_folds=guard,history_allowed=good,allowed=allowed)
 roles={str(k):[int(((d['fold']!=k)&(d['fold']!=h)&allowed).sum())for h in range(4)]for k in range(4)}
 log('verified donor budget',roles)
 done(TRACE.stem,[f],source=sha(Path(__file__)),inputs=PINS,outer=roles,values=info,role='historical_only',
    ancestor=INITIAL,omitted_language=list(MISSING),kernel='masked_direct_sum_unit_diagonal_v2',
    development_labels=0,priors=list(RULES),nominations=K,eligible=valid.sum(),ready=int(allowed.sum()),
    aliases=int(guard.sum()),unique_identities=int(len(np.unique(g))),historical_repeats=int((~good).sum()),
    seconds=time.time()-t,note='Historical active and report priors on independent nominations. Group and identity out-of-fold exclusion in every donor set. One repeated historical identity excluded throughout.')
def fixture():
 provenance();d=chemistry()
 import tempfile
 import residual_bank_legacy18 as old
 assert sha(HERE/'residual_bank_legacy18.py')==INITIAL
 ix=np.r_[MISSING,np.arange(499)]
 n=len(ix);d={k:v[ix]for k,v in d.items()if k in ('packed','graph','language')}
 i=np.arange(4,n);j=np.arange(4)
 np.testing.assert_array_equal(molecule(d,i,i),old.molecule(d,i,i))
 x=molecule(d,slice(None),slice(None))
 np.testing.assert_allclose(x,np.transpose(x),atol=5.e-6,rtol=0.)
 np.testing.assert_allclose(np.diag(x),1.,atol=2.e-5,rtol=0.)
 assert np.isfinite(x).all()and np.linalg.eigvalsh(x.astype('d')).min()>-5.e-5
 # Independent 0.8-mass comparison by removing the text contribution from
 # the original equation after inserting a single identical valid vector.
 alt=d.copy();alt['language']=d['language'].copy()
 alt['language'][:]=0.;alt['language'][:,0]=1.
 direct=old.molecule(alt,j,slice(None))-.2
 np.testing.assert_allclose(x[:4,:4],direct[:,:4]/.8,atol=1.e-6,rtol=0.)
 np.testing.assert_allclose(x[:4,4:],direct[:,4:]/np.sqrt(.8),atol=1.e-6,rtol=0.)
 for bad in [np.nan,np.inf,1.e-12]:
  sample=d['language'][0:1].copy();sample[0,0]=bad
  try:language(sample)
  except AssertionError:pass
  else:raise ValueError('Nonzero invalid embedding accepted')
 print('verified full index, four absent language rows, unchanged complete rows, unit diagonal and PSD')
 r=np.random.default_rng(54057)
 ids=np.stack([r.choice(TGT,K,replace=False)for _ in range(n)])
 rows={name:r.normal(size=ids.shape)for name in RULES}
 p=probabilities(ids,rows)
 with tempfile.TemporaryDirectory(dir=B)as folder:
  print(kernels(d,ids,p,Path(folder)))
if __name__=='__main__':
 cli=argparse.ArgumentParser();cli.add_argument('--fixture',action='store_true');f=cli.parse_args()
 with threadpool_limits(limits=THREADS):(fixture if f.fixture else run)()

