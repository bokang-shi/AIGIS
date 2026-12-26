"""Sealed chemical graph and conformer packets for the original benchmark.

A deterministic, symmetric pair permutation within each molecule and exact
bond distance is the geometry control. It preserves the full joint histogram
of distance and flexibility at each bond separation. Graph topology, atom,
bond stereo and the eligible population never change between arms.
"""
from spatial_views18 import *
from functools import lru_cache
DEST=OUT/'stereo';STORE=MODELS/'stereo'
TEMPORARY=(Path(os.environ['SCR'])/'fixed'if ON_CX3 else DEST/'trial')/'stereo'
ATOM=('element','pharmacophore','degree','hydrogen','charge','aromatic','ring','hybrid','chirality','mass')
TREATMENTS=('graph','geometry','permuted')
ARCHIVE=('spatial_pilot18','spatial_build18','spatial_views18','stereo_pack18')
KEYS=('node','bond','distance','permuted')
NVALID=471456;NQUERY=17651
SEED0=720079
@lru_cache(maxsize=None)
def addresses(n):
 i,j=np.triu_indices(n,1)
 seq=(j*(j-1))//2+i
 assert np.array_equal(np.sort(seq),np.arange(len(seq)))
 return i,j,seq
def atom(a,flag):
 cip=a.GetProp('_CIPCode')if a.HasProp('_CIPCode')else''
 label={'R':2,'r':4,'S':3,'s':5}.get(cip,1 if int(a.GetChiralTag())==0 else 6)
 return [a.GetAtomicNum(),int(flag),min(a.GetDegree(),30)+1,min(a.GetTotalNumHs(),30)+1,
         min(31,max(1,16+a.GetFormalCharge())),1+int(a.GetIsAromatic()),1+int(a.IsInRing()),
         min(22,int(a.GetHybridization()))+1,label,1+min(250,a.GetIsotope())]
def bond(b):
 kind={Chem.BondType.SINGLE:0,Chem.BondType.DOUBLE:1,Chem.BondType.TRIPLE:2,Chem.BondType.AROMATIC:3}.get(b.GetBondType(),4)
 stereo=min(6,int(b.GetStereo()))
 return LIMIT+kind+5*(int(b.GetIsConjugated())+2*int(b.IsInRing())+4*stereo)
def permute(g,seed):
 rng=np.random.default_rng(SEED0^int(seed))
 old=np.argsort(g,kind='stable')
 new=np.argsort(g.astype('d')+rng.random(len(g)),kind='stable')
 transfer=np.empty(len(g),'i4');transfer[old]=new
 assert np.array_equal(g[transfer],g)
 return transfer
def allocate0(n):
 return dict(node=np.zeros((n,LIMIT,len(ATOM)),'u1'),**{key:np.zeros((n,WIDTH),'u1')for key in KEYS[1:]})
def one(s,x,z,r):
 mol,state=model(s)
 assert mol is not None and state==1
 n=mol.GetNumAtoms();c=x['count'][r]
 assert n==x['atoms'][r]and seed_for(s)==x['seed'][r]and 0<c<=3
 nodes=np.asarray([atom(a,x['feature'][r,a.GetIdx()])for a in mol.GetAtoms()],'i4')
 assert nodes.shape==(n,len(ATOM))and nodes.min()>0 and nodes.max()<=255
 assert np.array_equal(nodes[:,0],x['atom'][r,:n])and np.array_equal(nodes[:,2]-1,x['degree'][r,:n])
 z['node'][r,:n]=nodes.astype('u1')
 i,j,seq=addresses(n)
 g=x['distance'][r,:len(i)]
 assert np.array_equal(Chem.GetDistanceMatrix(mol)[i,j],g)
 assert mol.GetNumBonds()==np.count_nonzero(g==1)
 row=z['bond'][r]
 row[seq]=g
 for b in mol.GetBonds():
  left,right=sorted([b.GetBeginAtomIdx(),b.GetEndAtomIdx()])
  position=(right*(right-1))//2+left
  assert row[position]==1
  row[position]=bond(b)
 assert row[:len(i)].min()>=2
 xyz=x['xyz'][r,:c,:n].astype('d')*.01
 d=np.stack([pdist(v)for v in xyz])
 mean=np.minimum(49,np.floor(d.mean(0)/.32)).astype('i4')
 sd=np.minimum(4,np.floor(d.std(0)/.25)).astype('i4')
 bin0=1+mean+50*sd
 cl=permute(g,x['seed'][r])
 z['distance'][r,seq]=bin0
 z['permuted'][r,seq]=bin0[cl]
 # Exact histograms including tertiary shape variability.
 hist=256*g.astype('i4')
 assert np.array_equal(np.sort(hist+bin0),np.sort(hist+bin0[cl]))
def run_small(item):
 first,ls,scan=item
 block=allocate0(len(ls))
 with rdBase.BlockLogs():
  for i,text in enumerate(ls):one(text,scan,block,i)
 return first,block
def inspect(z):
 n=z['atoms'].astype('i4');pairs=n*(n-1)//2
 assert np.all((n>=2)&(n<=LIMIT))
 for i in range(0,len(n),768):
  sl=slice(i,i+768)
  keep=np.arange(LIMIT)[None,:]<n[sl,None]
  assert np.all((z['node'][sl]>0)==keep[:,:,None])
  occ=np.arange(WIDTH)[None,:]<pairs[sl,None]
  for name in KEYS[1:]:
   assert np.array_equal(z[name][sl]>0,occ)
  assert np.array_equal(np.sort(z['permuted'][sl],axis=1),np.sort(z['distance'][sl],axis=1))
def chunk(d,files,step=256):
 for first in range(0,len(d['address']),step):
  sl=slice(first,first+step);q=d['address'][sl]
  yield first,[line(files,int(i))for i in q],subset(d,sl)
def check(z,d,files):
 inspect(z)
 sel=[0,1,len(z['node'])-1,1,0]
 first,block=run_small(next(chunk(subset(d,sel),files)))
 for name in KEYS:np.testing.assert_array_equal(z[name][sel],block[name])
 def summary(q):
  sizes=z['atoms'][q].astype('i8')
  pairs=int((sizes*(sizes-1)//2).sum())
  chiral=(z['node'][q,:,8]>1).sum()
  diff=np.count_nonzero(z['distance'][q]!=z['permuted'][q])
  return dict(n=int(q.sum()),total_pairs=pairs,changed=int(diff),changed_fraction=diff/pairs,
       chiral_positions=int(chiral),changed_rows=int(np.any(z['distance'][q]!=z['permuted'][q],axis=1).sum()),
       molecules_with_marked_stereo=int(np.any(z['node'][q,:,8]>1,axis=1).sum()))
 return [summary(z['address']<H),summary(z['address']>=H)]
def recipe(slot,parent):
 return dict(slot=slot,source=parent,code={s:sha(HERE/(s+'.py'))for s in ARCHIVE},chemistry=SOURCES,
          definitions=ATOM,parts=PARTS,inputs=TREATMENTS,reader=rdBase.rdkitVersion,shuffle_seed=SEED0,
          geometry='joint 0.32 A mean and 0.25 A standard deviation up to 49 and 4 bins respectively',
          labels=0,scope='original_only')
def signature(config):return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
def locations(slot):return STORE/f'chemistry_{slot}.npz',REPORT/f'stereo_pack_{slot}.json'
def packed(slot):
 p,receipt=locations(slot)
 r=json.loads(receipt.read_text());cfg=r['configuration']
 source=REPORT/f'spatial_build_{slot}.json'
 assert signature(cfg)==signature(recipe(slot,sha(source)))==r['signature']
 assert sha(p)==r['files'][p.name]
 z=read(p);inspect(z)
 assert len(z['atoms'])==r['rows'] and digest(z['address'])==r['index']
 return z,sha(receipt)
def pack(slot):
 assert ON_CX3 and 0<=slot<PARTS
 t=time.time();f,receipt=locations(slot)
 d,parent=source(slot);cfg=recipe(slot,parent);key=signature(cfg)
 if f.exists()and receipt.exists()and json.loads(receipt.read_text())['signature']==key:
  try:packed(slot);log('reused registered graph shard',slot);return
  except (AssertionError,OSError):log('rebuilding incomplete graph shard',slot)
 stage=subset(d,d['status']==1);del d
 n=len(stage['address']);z=allocate0(n)
 for k in ('address','atoms','count'):z[k]=stage[k]
 files=records()
 with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=THREADS)as pool:
  current=0
  for first,block in pool.map(run_small,chunk(stage,files)):
   assert first==current
   current+=len(block['node'])
   for name in KEYS:z[name][first:current]=block[name]
   if current%5120==0:log('encoded stereo graphs',current,n,round(time.time()-t,1))
  assert current==n
 stats=check(z,stage,files)
 compressed(f,**z)
 done(receipt.stem,[f],configuration=cfg,signature=key,summary=stats,rows=n,index=digest(z['address']),
      seconds=time.time()-t,bytes=f.stat().st_size,threads=THREADS)
 log('verified stereo graph shard',slot,stats,round(time.time()-t,2))
def small():
 assert not ON_CX3
 _,sig=registration(0)
 z=read(CACHE/sig[:16]/'0.npz');validate_block(z)
 d=subset(z,z['status']==1);files=records()
 first,out=run_small(next(chunk(d,files)))
 for key in ('atoms','address','count'):out[key]=d[key]
 stats=check(out,d,files)
 print('verified graph and matched geometry inputs',stats)
 return out
if __name__=='__main__':small()if '--fixture'in sys.argv else pack(SLOT-1)
