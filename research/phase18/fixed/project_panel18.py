"""Register document retrieval pairs for the original development role only.

Each training block contains two papers in the same source, receptor,
endpoint and activity class. Two different chemical identities per paper
give four distinct structures. A peer swap preserves chemistry and all
matched attributes. Historical cohort probes are omitted from all updates.
"""
from bench import *
from alias_projection18 import MOLECULES,MEASURED,PINS
from motif_features18 import MAPPING,MAP_SHA,H,ROLE
from series_paths18 import digest,compressed
import gc
WIDE=(RUN/'inputs/fixed'if ON_CX3 else OUT/'series')/'series_wide.npz'
WIDE_SHA='cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1'
ORIGINAL_RECEIPT='ac5881bf022092333e2f2f189eb29625eb62c95bdc7a3deb226556caca0dd1f4'
OUTPUT=OUT/'project';STORAGE=MODELS/'project'
CACHE=(Path(os.environ['SCR'])/'fixed'if ON_CX3 else OUTPUT/'test')/'project'
PANEL=STORAGE/'matched.npz'
NOTE=REPORT/'project_panel.json'
ND=30000
N_ID=450639
N_ROWS=481044
SEED=520290
PER_SOURCE=65536
MODES=('observed','reassigned','scaffold')
def register():
 assert sha(MOLECULES)==PINS[MOLECULES.name] and sha(MAPPING)==MAP_SHA and sha(WIDE)==WIDE_SHA
 assert sha(MEASURED)==PINS['reference']
 w=read(WIDE,'identity_group','broad_index','scaffold_group','scaffold_available')
 raw=read(MOLECULES,'eligible','fp',*['assay_'+v for v in ('doc','e','lig','t','source','y')])
 x=read(MAPPING,'index')['index']
 cp=w['broad_index'];identity=w['identity_group']
 assert len(cp)==N_ROWS and np.array_equal(np.unique(identity),np.arange(N_ID))
 assert np.all(np.diff(cp)>0)
 h=np.load(MEASURED,mmap_mode='r')
 query=raw['fp'][:,0]
 # The previous registered packet also checks connectivity and neutralized
 # identity against all query keys. Recheck exact primary fingerprints here.
 qset=set(map(bytes,query))
 for i in range(0,len(cp),4096):
  assert not any(bytes(v)in qset for v in h[cp[i:i+4096],0])
 motif=x[cp];j=np.argsort(motif,kind='stable')
 assert not np.any((np.diff(motif[j])==0)&(np.diff(identity[j])!=0))
 # Several chemical profiles can be linked by connectivity into one alias.
 # Choose the earliest historical profile as sole feature representative.
 first=np.full(N_ID,N_ROWS,'i4');np.minimum.at(first,identity,np.arange(N_ROWS))
 np.testing.assert_array_equal(identity[first],np.arange(N_ID))
 mol=motif[first];assert np.unique(mol).size==len(mol)and mol.max()<H
 scaffold=np.where(w['scaffold_available'][first],w['scaffold_group'][first],-1).astype('i4')
 use=raw['eligible'][raw['assay_t']]
 doc,ep,lig,t,src,y=[raw['assay_'+v][use].astype('i8')for v in ('doc','e','lig','t','source','y')]
 assert np.array_equal(src,doc>=19053)and doc.max()<ND and doc.min()>=0
 assert np.all(np.isin(y,[0,1]))and np.all(np.isin(ep,[0,1]))and len(t)==841466
 p=np.searchsorted(cp,lig);np.testing.assert_array_equal(cp[p],lig)
 a=identity[p].astype('i8')
 multi=np.unique(a*ND+doc)
 multiplicity=np.bincount(multi//ND,minlength=N_ID)
 assert np.count_nonzero(multiplicity)==447419
 doc_of=np.full(N_ID,-1,'i4');doc_of[a]=doc;doc_of[multiplicity!=1]=-1
 # Collapse every repeated identity, episode and target before assigning roles.
 code=(((a*ND+doc)*TGT+t)*2+ep)
 keys,begin,counts=np.unique(code,return_index=True,return_counts=True)
 signs=np.unique(code*2+y);conflict=np.bincount(np.searchsorted(keys,signs//2),minlength=len(keys))>1
 cell=dict(identity=a[begin].astype('i4'),doc=doc[begin].astype('i4'),target=t[begin].astype('i2'),
   endpoint=ep[begin].astype('i1'),sign=np.where(conflict,-1,y[begin]).astype('i1'))
 eligible=raw['eligible']
 archive=dict(mol=mol,scaffold=scaffold,eligible=eligible,doc_of=doc_of,multiplicity=multiplicity.astype('i4'),**cell)
 one=multiplicity[cell['identity']]==1
 shortlist=np.flatnonzero(multiplicity==1)
 hold=np.zeros(N_ID,bool)
 # A chemical identity can never enter a training block and the diagnostic
 # set. Historical chemistry may contribute only unsupervised dictionary
 # counts before this split. These probes are internal development controls.
 rng=np.random.default_rng(SEED)
 hold[shortlist]=rng.random(len(shortlist))<.04
 archive['hold']=hold
 assert not np.any(hold[multiplicity!=1])
 notes=dict(primary_analogues=len(cp),unique_identity=len(mol),eligible_chemistry=int((multiplicity>0).sum()),
   historical_events=len(t),events_by_source=np.bincount(src).tolist(),profiles_collapsed=int(counts.sum()-len(counts)),
   cell_count=len(keys),conflicts=int(conflict.sum()),multi_document_identities=int((multiplicity>1).sum()),
   single_document_identities=int((multiplicity==1).sum()),held_history=int(hold.sum()),
   single_document_cells=int(one.sum()),by_endpoint=np.bincount(ep).tolist(),
   donors_registered=ORIGINAL_RECEIPT,development_fingerprint_matches=0,eligible=int(eligible.sum()))
 return archive,notes
def blocks(data,cross=False):
 chem=data['identity'];doc=data['doc'];ep=data['endpoint'];sign=data['sign'];t=data['target']
 ok=(data['doc_of'][chem]>=0)&(~data['hold'][chem])&(sign>=0)
 if cross:ok&=data['scaffold'][chem]>=0
 j=np.flatnonzero(ok)
 src=(doc>=19053).astype('i8')
 category=((src*2+ep)*TGT+t)*2+sign
 strata=(category*ND+doc)[j]
 order=np.lexsort((chem[j],data['scaffold'][chem[j]],strata))
 j=j[order];strata=strata[order];a=chem[j];s=data['scaffold'][a]
 assert np.all(doc[j]==data['doc_of'][a])
 assert np.unique(strata*N_ID+a).size==len(a)
 keys,addr,n=np.unique(strata,return_index=True,return_counts=True)
 valid=n>1
 if cross:valid&=s[addr]!=s[addr+n-1]
 cat=keys//ND
 counts=np.bincount(cat[valid],minlength=4*TGT*2)
 valid&=counts[cat]>1
 counts[counts<2]=0
 runs=np.r_[0,1+np.flatnonzero((strata[1:]!=strata[:-1])|(s[1:]!=s[:-1])),len(strata)]
 left=np.repeat(runs[:-1],np.diff(runs));size=np.repeat(np.diff(runs),np.diff(runs))
 chosen=np.flatnonzero(valid)
 labels=cat[chosen]
 src=labels//(4*TGT)
 peer=np.repeat(np.r_[0,counts.cumsum()[:-1]],counts)
 assert len(peer)==len(labels)and np.all(counts[labels]>1)
 return dict(index=j,identity=a,scaffold=s,strata=strata,sizes=n[chosen],start=addr[chosen],key=keys[chosen],cat=labels,
    source=src,peer=peer,degree=counts[labels],first=left,width=size,cross=cross)
def generate(data,arr,epoch,n=PER_SOURCE):
 rng=np.random.default_rng(SEED+epoch*1501)
 source=arr['source'];size=arr['sizes'];left=arr['start']
 # Sample papers with sublinear size dependence so very large screens do
 # not dominate. The two historical sources contribute equal block counts.
 picks=[]
 for j in range(2):
  v=np.flatnonzero(source==j)
  weight=np.sqrt(np.minimum(size[v],256))
  picks.append(rng.choice(v,size=n,p=weight/weight.sum()))
 first=rng.permutation(np.concatenate(picks))
 second=arr['peer'][first]+rng.integers(arr['degree'][first]-1)
 second+=second>=first
 assert np.all(arr['cat'][first]==arr['cat'][second])
 assert np.all(arr['key'][first]!=arr['key'][second])
 positions=np.stack([first,second],axis=1)
 origin=left[positions];width=size[positions]
 a=origin+rng.integers(width)
 if arr['cross']:
  skip=arr['width'][a];at=arr['first'][a]
 else:skip=1;at=a
 b=origin+rng.integers(width-skip)
 b+=np.where(b>=at,skip,0)
 assert np.all(arr['strata'][a]==arr['strata'][b])
 if arr['cross']:assert np.all(arr['scaffold'][a]!=arr['scaffold'][b])
 ka=arr['identity'][a];kb=arr['identity'][b]
 pairs=np.stack([ka,kb],axis=2).astype('i4')
 assert not data['hold'][pairs].any()
 assert (np.diff(np.sort(pairs.reshape(-1,4),axis=1),axis=1)>0).all()
 doc=data['doc_of'][pairs]
 assert (doc>=0).all()and (doc[:,:,0]==doc[:,:,1]).all()and (doc[:,0,0]!=doc[:,1,0]).all()
 stamp=arr['cat'][first]
 assert np.array_equal(np.bincount(stamp//(4*TGT)),[n,n])
 assert np.array_equal(np.sort(pairs[:,:,1].ravel()),np.sort(pairs[:,::-1,1].ravel()))
 proof=dict(seed=SEED+epoch*1501,blocks=len(pairs),source=np.bincount(stamp//(4*TGT)).tolist(),
    targets=int(np.unique((stamp//2)%TGT).size),papers=int(np.unique(doc).size),
    identities=int(np.unique(pairs).size),identical_scaffolds=int((arr['scaffold'][a]==arr['scaffold'][b]).sum()),
    layout=digest(pairs),tag=digest(stamp),cross=bool(arr['cross']))
 return pairs,proof
def check_inputs(dataset,arrs):
 for cross,pairs in arrs.items():
  profiles=dataset['mol'][pairs]
  assert np.all(np.diff(np.sort(profiles.reshape(-1,4),axis=1),axis=1)>0)
  if cross:assert np.all(dataset['scaffold'][pairs[:,:,0]]!=dataset['scaffold'][pairs[:,:,1]])
def main(local=False):
 if not local:assert ON_CX3
 t=time.time()
 if not ON_CX3:
  f=REPORT/'series_wide_packet.json'
  assert sha(f)==ORIGINAL_RECEIPT and json.loads(f.read_text())['overlap_original']==dict(connectivity=0,radius2=0)
 data,summary=register();log('registered C/P23 identities',summary)
 stats={};panels={}
 for cross in (False,True):
  mat=blocks(data,cross)
  pairs,s0=generate(data,mat,0)
  again,rep=generate(data,mat,0)
  np.testing.assert_array_equal(pairs,again);assert rep==s0
  panels[cross]=pairs
  stats[str(cross)]=s0
  log('registered matched document pairs',s0)
 check_inputs(data,panels)
 if local:return
 compressed(PANEL,**data)
 done(NOTE.stem,[PANEL],source=sha(Path(__file__)),scope=ROLE,outcomes=0,configuration=dict(wide=WIDE_SHA,inputs=PINS,map=MAP_SHA),
       historical=summary,blocks=stats,seconds=time.time()-t)
def verified():
 record=json.loads(NOTE.read_text())
 assert record['source']==sha(Path(__file__))and record['scope']==ROLE and record['outcomes']==0
 assert record['configuration']==dict(wide=WIDE_SHA,inputs=PINS,map=MAP_SHA)
 assert record['files'][PANEL.name]==sha(PANEL)
 return read(PANEL),record
if __name__=='__main__':main('--test'in sys.argv)
