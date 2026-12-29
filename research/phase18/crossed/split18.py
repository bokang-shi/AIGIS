"""Crossed development exclusions on the archived training prefixes only."""
from paths18 import *
import coldmetric
ROOT=Path(__file__).resolve().parent
HOME=ROOT.parents[1]/'cold_ceiling_2026-12-23'/'dtn' if LOCAL else Path(os.environ['CZ'])/'inputs'
SEEDS=(18331,9111,33739,79137,20261220,20261221)
TAGS=('bindingdb','biosnap')
AXES=('drug','t','dc','tc')
METRICS=('auc','ap','within_drug','micro_drug','within_receptor','micro_receptor')
def choose(slot):
 assert 1<=slot<=12
 return TAGS[(slot-1)//6],SEEDS[(slot-1)%6]
def inputs(name,seed,raw=True):
 assert name in TAGS and seed in SEEDS
 f=HOME/(name+'.npz')
 row=load(ROOT/'manifest.json')[f.name]
 assert sha(f)==row['sha256'] and f.stat().st_size==row['bytes'] and tuple(row['seeds'])==SEEDS
 a=read(f,*AXES,'y','fold'+str(seed),'primary'+str(seed),'static'+str(seed),*(['properties','bits','graph','esm','ph'] if raw else []))
 assert len(a['y'])==row['rows'] and set(np.unique(a['y']))=={0,1}
 for k in ('fold','primary','static'):a[k]=a.pop(k+str(seed))
 return a,row['sha256']
def previous(name,seed):
 # Restrict to the fixed exclusion identities and reference-side features.
 key=f'nested_{name}_{seed}.npz'
 src=HOME/key if not LOCAL else HOME/'nested_temp.npz'
 info=load(ROOT/'nested_inputs.json')[key]
 assert src.stat().st_size==info['bytes'] and sha(src)==info['sha']
 return np.load(src,allow_pickle=False),info['sha']
def exclude(z,r,q):
 assert len(r) and len(q)
 for k in AXES:assert not np.intersect1d(z[k][r],z[k][q]).size,k
def cells(z,seed):
 rng=np.random.default_rng(seed)
 def axis(k):
  u,f=np.unique(z[k],return_inverse=True)
  return (rng.permutation(len(u))%4)[f.ravel()]
 a,c=axis('dc'),axis('tc')
 for i in range(4):
  for j in range(4):
   r=np.flatnonzero((a!=i)&(c!=j));q=np.flatnonzero((a==i)&(c==j))
   exclude(z,r,q)
   assert (z['fold'][q]==4*i+j).all()
   yield 4*i+j,r,q
def nested(z,v,fold,r,q):
 k=f'{fold//4}{fold%4}'
 assert np.array_equal(v['r'+k],r) and np.array_equal(v['i'+k],q)
 e=v['episode'+k]
 assert (e[len(r):]==9).all() and len(e)==len(r)+len(q)
 a=e[:len(r)]
 assert np.array_equal(np.unique(a),np.arange(9))
 for j in range(9):
  exclude(z,r[(a//3!=j//3)&(a%3!=j%3)],r[a==j])
 return a
def score(z,x):
 return coldmetric.assess(z,x,ids=z['fold'])
def report(z,tag,raw,methods,extra,files,**kw):
 assert len(set(methods))==len(methods)
 x=np.column_stack([raw[k] for k in methods])
 m=score(z,x)
 assert np.isfinite(m[:,:,:2]).all()
 p=O/'crossed'/f'{tag}.npz';s=F/'crossed'/f'{tag}.tsv'
 save(p,x=x,names=np.array(methods),fold=z['fold'],metrics=m,**extra)
 rows=[dict(arm=k,**dict(zip(METRICS,a)))for k,a in zip(methods,np.nanmean(m,0))]
 table(s,rows)
 for r in sorted(rows,key=lambda u:-u['auc'])[:6]:stamp(tag,r['arm'],round(r['auc'],6),round(r['ap'],6))
 done(tag,files+[p,s],metrics=METRICS,arms=methods,**kw)
