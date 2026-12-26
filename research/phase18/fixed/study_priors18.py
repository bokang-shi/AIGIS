"""Estimate which historical studies and protein panels resemble a new query.

Contrasts in the native predictor can have zero mean over a single-target
document. Here the separate question is absolute measurement support,
including single-target documents. All inputs are historical or molecular.
No query outcomes, groups, incumbent scores or query-set statistics are used.
"""
from bench import *
from scipy.sparse import csr_matrix,diags
import gc
H=658360
SOURCE=RUN/'inputs/fixed'if ON_CX3 else OUT/'direction'
CHEM=SOURCE if ON_CX3 else OUT/'topology'
DIRECTION=SOURCE/'direction18.npz';TOPOLOGY=CHEM/'topology18.npz'
PACKED=Path(os.environ['WORK'])/'phase17/input/measured.npy'if ON_CX3 else R16/'molecular/packed.npy'
INPUTS={'direction18.npz':'e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3',
        'topology18.npz':'e82559c48771bc4316a931cf7e4910e06351ffb072e118e71eb9a797c687183b',
        'measured.npy':'43c583fc86b7d68de74a3c023297d17ef860ef0636a8f7ec21dd4bcdec902a2c'}
BLOCKS=('base','multi','single','permuted','linked','relinked')
SIZES=(96,32,24);K=sum(SIZES);W=K+72
NAMES=('precise','broad','rare','core')
def digest(z):return hashlib.sha256(np.ascontiguousarray(z).view(np.uint8)).hexdigest()
def load_history():
 for path,key in [(DIRECTION,'direction18.npz'),(TOPOLOGY,'topology18.npz'),(PACKED,'measured.npy')]:
  assert sha(path)==INPUTS[key],key
 assert PACKED.stat().st_size==842700928
 p=read(DIRECTION,'eligible','descriptor','fp','qp_query','qp_donor','qp_size',
         *['assay_'+k for k in 'lig doc t y px source e year'.split()])
 p.update(read(TOPOLOGY,'native','rare_s','rare_f'))
 assert len(p['assay_y'])==850278 and (p['eligible'].sum(),p['native'].shape)==(2117,(N,192))
 return p

def sparse(i,j,data,shape):
 a=csr_matrix((data.astype('f'),(i,j)),shape=shape)
 a.sum_duplicates();a.eliminate_zeros();a.sort_indices()
 return a
def binary(x):
 m=x.copy().tocsr();m.eliminate_zeros();m.data.fill(1.)
 return m
def norm(x,exponent=1.):
 s=np.asarray(x.sum(1)).ravel().clip(1.e-12)
 return x.multiply((s**(-exponent))[:,None]).tocsr()
def scaled(x,weight):return x.multiply(weight[:,None]).tocsr()
def canonical(p):
 d=p['assay_doc'];l=p['assay_lig'];t=p['assay_t'];y=p['assay_y'].astype('f')
 n=int(d.max())+1;row=np.ones(len(t),'f')
 inc=binary(sparse(l,d,row,(H,n)))
 size=np.diff(inc.tocsc().indptr)
 deg=np.diff(inc.indptr)
 assert n==22361 and inc.nnz==551339 and deg.max()<=127 and size.min()>0
 assay=sparse(d,t,row,(n,TGT));width=np.diff(assay.indptr)
 pos=sparse(d,t,y,(n,TGT));neg=sparse(d,t,1.-y,(n,TGT))
 source=np.bincount(d,weights=p['assay_source'])/np.bincount(d)
 assert np.isin(source,[0.,1.]).all()
 # An outcome-free assignment permutation among documents matching source,
 # measured target count, and a logarithmic unique-compound count bin.
 seed=27391;rng=np.random.default_rng(seed)
 order=np.lexsort((rng.uniform(size=n),np.floor(np.log2(size)),width,source))
 strata=source*100000.+width*32.+np.floor(np.log2(size))
 starts=np.r_[0,np.flatnonzero(np.diff(strata[order]))+1,n]
 perm=np.arange(n)
 for i,j in zip(starts[:-1],starts[1:]):
  if j-i>1:perm[order[i:j]]=np.roll(order[i:j],1)
 assert np.array_equal(strata[perm],strata)and np.array_equal(np.sort(perm),np.arange(n))
 # Put less emphasis on ubiquitous historical ligands shared by many papers.
 canon=scaled(inc,deg.clip(1).astype('f')**-.72)
 union=(canon.T@canon).tocsr();union.setdiag(0.);union.eliminate_zeros()
 links=union.multiply((size.astype('f')**-.48)[None,:]).tocsr()
 move=norm(links)
 assert not np.any(move.diagonal())and np.allclose(np.asarray(move.sum(1)).ravel()[np.diff(move.indptr)>0],1.,atol=.0001)
 # Per document, normalized salience of targets actually measured there.
 weighted=assay.copy();weighted.data=weighted.data**.74
 share=norm(weighted)
 i,j=assay.nonzero();cnt=assay.data.astype('f')
 assert np.allclose(np.asarray(assay[i,j]).ravel(),cnt)
 active=np.asarray(pos[i,j]).ravel()
 prior=(active+.4)/(cnt+.8)
 q=sparse(i,j,prior,(n,TGT))
 weight=share.multiply(q).tocsr()
 inactive=(share-weight).tocsr()
 assert np.max(np.abs((weight+inactive-share).data),initial=0.)<1.e-5
 # Assay labels are aggregated only within their historical study.
 dated=np.nan_to_num(p['assay_year'].astype('f'),nan=2000.)
 recent=sparse(d,t,(dated>=2020).astype('f'),(n,TGT))
 u=sparse(i,j,1./cnt,(n,TGT))
 recent=share.multiply(recent).multiply(u).tocsr()
 absolute={'mass':share,'active':weight,'weak':inactive,
    'article':scaled(share,(1.-source).astype('f')),'recent':recent,
    'short':scaled(share,(size<=16).astype('f'))}
 def view(which):
  return {key:scaled(z,which.astype('f'))for key,z in absolute.items()}
 single=view(width==1);multi=view(width>1)
 layers={'single':single,'permuted':{k:v[perm]for k,v in single.items()},'multi':multi,
   'linked':{k:(move@v).tocsr()for k,v in absolute.items()},
   'relinked':{k:(move@v[perm]).tocsr()for k,v in absolute.items()}}
 for a,b in [('single','permuted'),('linked','relinked')]:
  # Controls keep the total transported measurement mass in every document.
  assert np.allclose(layers[a]['mass'].sum(1).A1,layers[b]['mass'].sum(1).A1,atol=1.e-5)
 direct=sparse(l,t,row,(H,TGT));pres=binary(direct)
 inv=direct.copy();inv.data=1./inv.data
 signal=lambda v:sparse(l,t,v,(H,TGT)).multiply(inv).tocsr()
 known=np.isfinite(p['assay_px'])
 quant=np.where(known,np.tanh(.75*(p['assay_px']-6.5)),0.).astype('f')
 direct={'mass':pres,'active':signal(y),'weak':signal(1.-y),'recent':signal((dated>=2020).astype('f')),
         'article':signal(1.-p['assay_source']),'quant':signal(quant),'end':signal(p['assay_e'])}
 meta=dict(documents=n,links=inc.nnz,single=int((width==1).sum()),single_rows=int((width[d]==1).sum()),
  shared_bonds=move.nnz,connected_documents=int((np.diff(move.indptr)>0).sum()),permuted=int((perm!=np.arange(n)).sum()),
  single_permuted=int(((perm!=np.arange(n))&(width==1)).sum()),perm_sha=digest(perm),seed=seed)
 assert meta['single']==11847 and meta['single_permuted']>=11700
 log('historical study corpus',meta)
 return dict(link=canon,plain=inc,size=size.astype('f'),width=width,direct=direct,layers=layers,meta=meta)

def donor_weights(p,rows,archive):
 ids=p['native'][rows];m=len(rows)
 # Recompute the exact five-view mean Dice weights from fingerprints, not
 # from incumbent target scores. Exact-match exclusion is carried forward.
 count=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 sims=np.empty_like(ids,dtype='f')
 for i in range(0,m,24):
  sl=slice(i,i+24);a=archive[ids[sl]];b=p['fp'][rows[sl],None]
  num=count[a&b].sum(3);den=count[a].sum(3)+count[b].sum(3)
  sims[sl]=(2.*num/den.clip(1)).mean(2)
 assert np.max(np.diff(sims,axis=1))<2.e-5 and np.max(sims)<.9999995
 def wrap(j,s):
  ix,iy=np.where(j>=0)
  return sparse(ix,j[ix,iy],s[ix,iy],(m,H))
 precise=wrap(ids[:,:24],np.exp(36.*(sims[:,:24]-sims[:,:1])))
 broad=wrap(ids,np.exp(12.*(sims-sims[:,:1])))
 rank=(1./(1.+np.arange(64)/5.)**1.23).astype('f')
 rare=wrap(p['rare_s'][rows],np.broadcast_to(rank,(m,64)))+wrap(p['rare_f'][rows],np.broadcast_to(rank,(m,64)))
 lookup=np.full(N,-1,'i4');lookup[rows]=np.arange(m)
 take=lookup[p['qp_query']];i=take>=0
 q=take[i];d=p['qp_donor'][i];core=p['qp_size'][i]
 fraction=core/np.maximum(p['descriptor'][d,0],p['descriptor'][p['qp_query'][i]+H,0])
 exact=sparse(q,d,np.exp(5.*(fraction-1.)),(m,H))
 weights={name:norm(x)for name,x in zip(NAMES,(precise,broad,rare,exact))}
 return weights,sims

def doc_weights(donor,archive):
 # Absolute study salience. The weighting uses only ligand membership and
 # study counts, never response signs or target identities.
 counted=(binary(donor)@archive['plain']).tocsr()
 mass=(donor@archive['link']).tocsr()
 observed=np.diff(donor.indptr).astype('f')
 expected=observed[np.repeat(np.arange(len(observed)),np.diff(counted.indptr))]*archive['size'][counted.indices]/H
 lift=np.log1p(counted.data/(.3+expected))
 counted.data=(.25+lift)*np.power(counted.data,.32)
 salience=mass.multiply(counted).tocsr()
 salience.data=salience.data**.83
 return norm(salience)
def first_unique(scores,occupied,width):
 scores[occupied]=-1.e10
 best=np.argsort(-scores,axis=1,kind='stable')[:,:width]
 pos=take(scores,best)>1.e-10;ii,jj=np.where(pos)
 occupied[ii,best[ii,jj]]=True
 return np.where(pos,best,-1).astype('i2')

def encode(p,db,rows,nominees,packed):
 w,sim=donor_weights(p,rows,packed);m=len(rows)
 studies={key:doc_weights(v,db)for key,v in w.items()}
 score=[np.zeros((m,TGT),'f')for _ in range(3)]
 matrices={}
 for key in NAMES:
  direct=(w[key]@db['direct']['active']).tocsr()
  active=(w[key]@db['direct']['mass']).tocsr()
  score[0]+=direct.toarray()+.37*active.toarray()
  for name in ('multi','single','linked'):
   salience=db['layers'][name]
   v=(studies[key]@(salience['active']+.37*salience['mass'])).tocsr()
   score[2 if name=='linked'else 1]+=v.toarray()
 # Query context independent of the learned target heads. Original 72 IDs
 # are appended solely for extra inference positions, never fit examples.
 occupied=np.broadcast_to(~p['eligible'],(m,TGT)).copy()
 proposals=[first_unique(z,occupied,width)for z,width in zip(score,SIZES)]
 present=np.column_stack(proposals)
 # If fewer than ten distinct measured candidates were nominated, fill
 # only that shortfall with high historical support. The same fallback is
 # used in every arm, including both document permutations.
 filled=np.zeros(m,'u1');short=(present>=0).sum(1)
 if np.any(short<10):
  popularity=db['direct']['mass'].sum(0).A1
  order=np.argsort(-popularity,kind='stable')
  for row in np.flatnonzero(short<10):
   n=10-int(short[row]);new=order[~occupied[row,order]][:n]
   cols=np.flatnonzero(present[row]<0)[:n]
   present[row,cols]=new;filled[row]=n
 ids=np.column_stack([present,nominees]).astype('i2')
 assert ids.shape==(m,W)
 good=ids>=0;ri,cj=np.where(good);target=ids[ri,cj]
 assert np.all(p['eligible'][target])
 values=[];labels=[];kinds=[]
 def feature(group,name,z):
  a=np.asarray(z).ravel().astype('f')
  assert a.shape==(len(ri),)and np.isfinite(a).all()
  values.append(a.astype('f2'));labels.append(name);kinds.append(group)
 for name,x in db['direct'].items():
  if name not in ('quant','end'):feature('base','historical_'+name,np.log1p(x.sum(0).A1[target]))
 for j in (0,3,23,95,191):feature('base','similarity_'+str(j),sim[ri,j])
 for name,prob in w.items():
  feature('base',name+'_concentration',(prob.multiply(prob)).sum(1).A1[ri])
  for field,value in db['direct'].items():
   mat=(prob@value).tocsr()
   x=np.asarray(mat[ri,target]).ravel()
   feature('base',name+'_direct_'+field,np.arcsinh(x*36.))
   if field in ('active','mass','weak'):
    peak=mat.max(1).toarray().ravel()
    feature('base',name+'_relative_'+field,x/(.015+peak[ri]))
  for group,coords in db['layers'].items():
   for field,value in coords.items():
    if name in ('core','rare')and field in ('article','short','recent'):continue
    if group in ('linked','relinked')and field in ('article','short','recent'):continue
    mat=(studies[name]@value).tocsr()
    x=np.asarray(mat[ri,target]).ravel()
    feature(group,name+'_'+group+'_'+field,np.arcsinh(x*36.))
    if field=='mass':
     peak=mat.max(1).toarray().ravel()
     feature(group,name+'_'+group+'_share',x/(.015+peak[ri]))
     effective=mat.sum(1).A1
     feature(group,name+'_'+group+'_coverage',effective[ri])
 out=np.column_stack(values)
 assert len(labels)==len(set(labels))and np.isfinite(out).all()
 return ids,ri,cj,out,np.asarray(labels),np.asarray(kinds),filled

def build(p,nominees,rows):
 db=canonical(p)
 fp=np.load(PACKED,mmap_mode='r');start=time.time()
 ids=[];feat=[];fallback=[];features=None;kinds=None
 for i in range(0,len(rows),384):
  sl=rows[i:i+384]
  slate,ix,j,view,keys,groups,pad=encode(p,db,sl,nominees[sl],fp)
  if features is None:features=keys;kinds=groups
  assert np.array_equal(features,keys)and np.array_equal(kinds,groups)
  ids.append(slate);feat.append(view);fallback.append(pad)
  if i==0 or (i//384)%10==9:log('matrix',i+len(sl),'width',len(keys),'seconds',round(time.time()-start,1))
 ids=np.vstack(ids);x=np.vstack(feat)
 assert np.array_equal(ids[:,K:],nominees[rows])
 validate(ids[:,:K],p['eligible'],pad=True)
 assert np.count_nonzero(ids>=0)==len(x)
 offset=np.r_[0,np.cumsum((ids>=0).sum(1))]
 assert np.all((ids[:,:K]>=0).sum(1)>=10)
 return dict(ids=ids,x=x,offset=offset,names=features,group=kinds,config=db['meta'],fallback=np.concatenate(fallback))

