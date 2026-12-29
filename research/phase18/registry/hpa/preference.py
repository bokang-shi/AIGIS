"""Dated HPA chemical preference transfer over every unmeasured receptor."""
from opportunity import *
from scipy.linalg import cho_factor,cho_solve
BATCH=48
WIDE=184
METHODS=('kernel','plus','swap1','swap2','swap3','raw_plus','raw','residual','tissue','location','rna',
 'prior0','prior','old','target','conditional','both','both_swap1','both_swap2','both_swap3')
LATE_NAMES=('offaxis','supported_late')
def molecules(c,late=None):
 # Background calibration may use earlier measurements only.
 check((c.date in TEST and late is None)or(c.date==WHEN[-1]and late in LATE_NAMES))
 key='horizon_support_'+(late or c.date)
 h=item(pin(PINS_FILE,PINS))[key]
 j=item(pin(BASE/'publication/journal'/(key+'.json'),h))
 m=j['meta'];check(m['geometry']==c.manifest and m['release']==c.date and m['bank']==TRAIN and m['fp']==FP_SHA)
 [(p,s)]=j['files'].items()
 path=pin(BASE/p.replace(chr(92),'/'),s)
 check(path.name==((late+'.npz')if late else'molecular.npz'))
 if late:
  sys.path.insert(0,str(HERE_HPA.parent/'alloc_late'))
  from bridge import positions,PIN_LABEL
  check(m['panel']==PIN_LABEL[late])
  pos,keep=positions(late)
  ids=ix=np.asarray(pos[keep],dtype='i4')
 else:ids,ix=query_registry(c)
 check((np.diff(ix)>0).all())
 with np.load(path,allow_pickle=False)as f:
  origin=f['origin'];v=f['ids'][ix].astype('i4');x=f['x'][ix].astype('f');columns=list(f['cols'])
 check(np.array_equal(origin[ix],ids) and len(origin)==j['rows'])
 check(v.shape==(len(ix),64) and np.isfinite(x).all() and x.shape[:2]==v.shape)
 check((np.diff(np.sort(v,axis=1),axis=1)>0).all()and np.isin(v,c.all_donors).all())
 return NS(x=x,v=v,columns=columns,ix=ix,ids=ids,ref=dict(manifest=h,data=s,rows=digest(ix),ids=digest(ids)))
def chemical(v,x,columns,donors):
 # Coordinates are pre-cutoff target addresses, not template ligands.
 col=lambda k:x[:,:,columns.index(k)]
 w=0.
 for key in ('local','sharp'):
  act=col(key+'_fraction');check((act>=0.).all()and(act<=1.).all())
  w=w+.5*col(key)**2*(.15+.85*act)
 rev=np.full(N,-1,'i4');rev[donors]=np.arange(len(donors))
 ok=rev[v]>=0
 w*=ok;total=w.sum(1)
 w/=total[:,None].clip(1.e-9)
 z=csr_matrix((w.ravel(),rev[v].clip(min=0).ravel(),np.arange(len(v)+1)*64),shape=(len(v),len(donors)))
 z.eliminate_zeros();z.sort_indices()
 check(np.allclose(z.sum(1).A.ravel(),total>0))
 return z
def foundation(c):
 # Remove every donor whose canonical sequence also occurs among the recipients.
 d=c.all_donors;seq=get_axis().seq_group
 twin=np.isin(seq[d],seq[c.risk])
 donors=d[(~twin)&c.profile.present[d]]
 fam,role=annotated(c.profile)
 e=np.load(REG/'full/esm.npy',mmap_mode='r')
 check(e.shape==(N,3,1280))
 src=e[donors,2].astype('f');mu=src.mean(0);sd=src.std(0).clip(.04)
 center=unit(((src-mu)/sd).clip(-6,6))
 k=np.empty((N,len(donors)),'f')
 fam_d=fam[donors].T;role_d=role[donors].T
 for i in range(0,N,768):
  g=slice(i,i+768)
  body=unit(((e[g,2].astype('f')-mu)/sd).clip(-6,6))
  q=.42*(body@center.T)
  q+=.34*(fam[g]@fam_d).toarray()
  q+=.24*(role[g]@role_d).toarray()
  k[g]=q*c.profile.present[g,None]
 del e
 check(np.isfinite(k).all()and np.allclose(k[donors],k[donors].T,atol=1.e-5))
 mu=np.sqrt(np.bincount(c.history.target,minlength=N)[donors]).astype('f');mu/=mu.sum()
 return donors,k,mu,dict(donors=len(donors),history=len(d),twin=int(twin.sum()),
    missing=int((~c.profile.present[d]).sum()),ids=digest(donors),k=digest(k),background=digest(mu))
def representation(a,donors):
 # Preserve uncertainty for the IF assay. Normalize within one profile and release.
 dense='cell_rna' in vars(a)
 def marker(x):
  x=x.astype('f')
  df=(x[donors]>0).sum(0)
  idf=np.log1p(len(donors)/(df+8)).astype('f')**.7
  return unit(x*idf)
 out={'tissue':marker(a.tissue),'location':marker(a.compartment)*a.confidence[:,None]}
 if dense:
  for key in ('tissue_rna','cell_rna'):
   x=getattr(a,key).astype('f');m=getattr(a,key+'_valid')
   x-=x.mean(1,keepdims=True,dtype='f8').astype('f')
   x[~m]=0
   out[key]=unit(x)
 for x in out.values():check(np.isfinite(x).all()and not np.any(x[a.mapping<0]))
 return out
def ridge(k,donors,x,perm):
 # One Cholesky solution per modality. The inverse diagonal yields true
 # leave-one-donor-out residuals at fixed, unlabeled protein descriptors.
 valid=(x!=0).any(1);j=np.flatnonzero(valid[donors])
 check(len(j)>50)
 mat=np.array(k[donors[j,None],j],dtype='f8')
 mat=(mat+mat.T)*.5
 mat[np.diag_indices(len(j))]+=1.
 inv=cho_solve(cho_factor(mat,check_finite=False),np.eye(len(j)),check_finite=False)
 diag=np.diag(inv)[:,None].copy()
 y=[x[donors[j]]]
 for pp in perm:
  v=pp[donors[j]]
  check(np.isin(v,donors).all() and valid[v].all())
  y.append(x[v])
 beta=inv@np.column_stack(y)
 result=[];support=np.flatnonzero(valid)
 for b in np.split(beta,len(y),axis=1):
  diff=np.zeros_like(x)
  for start in range(0,len(support),2048):
   g=support[start:start+2048]
   diff[g]=x[g]-k[g[:,None],j]@b.astype('f')
  diff[donors[j]]=b/diag
  result.append(unit(diff)*np.linalg.norm(x,axis=1)[:,None])
 return result
def setup(c):
 a=opened(c.date)
 p=prior_load(c.date)
 check(np.array_equal(c.risk,p['rows'])and not ((a.mapping>=0)&~c.profile.present).any())
 d,k,mu,account=foundation(c)
 log('kernel',c.date,len(d),'peak',status())
 x=representation(a,d)
 # Split missing/sequence-vetoed proteins from eligible donors for exchanges.
 group=np.zeros(N,'i4');group[d]=1;group[c.risk]=2
 for i,m in enumerate(x.values()):group+=((m!=0).any(1).astype('i4')<<(2+i))
 perm=[blockswap(a,group,81733+c.year+137*i)for i in range(3)]
 check(all(np.isin(v[d],d).all()for v in perm))
 residual={key:ridge(k,d,m,perm)for key,m in x.items()}
 account['permuted_donors']=[int((v[d]!=d).sum())for v in perm]
 account['swaps']=[digest(v)for v in perm]
 account['expression']={key:[int(((m[d]!=0).any(1)).sum()),int(((m[c.risk]!=0).any(1)).sum())]for key,m in x.items()}
 account['covered']=int(c.profile.present[c.risk].sum())
 active=np.sum(np.column_stack([(m!=0).any(1)for m in x.values()]),axis=1)
 scale=np.sqrt(active.clip(min=1)).astype('f')[:,None]
 pack={'raw':np.column_stack(list(x.values()))/scale,'tissue':x['tissue'],'location':x['location']}
 if 'cell_rna'in x:pack['rna']=np.column_stack([x['cell_rna'],x['tissue_rna']])
 for i,key in enumerate(('residual','swap1','swap2','swap3')):
  pack[key]=np.column_stack([r[i]for r in residual.values()])/scale
 embedding={key:(np.ascontiguousarray(v[d],'f'),np.ascontiguousarray(v[c.risk],'f'))for key,v in pack.items()}
 account['embeddings']={key:[digest(m)for m in values]for key,values in embedding.items()}
 prior={k:scaled(p['event_'+k][None,:])[0]for k in ('archive','context','swap1','swap2','swap3')}
 # Retain only positive kernel links in the baseline and suppress weak links.
 kb=np.ascontiguousarray(k[c.risk].T);np.maximum(kb,0.,out=kb);kb*=kb
 back=mu@kb
 return NS(d=d,risk=c.risk,kb=kb,back=back,emb=embedding,prior=prior,mu=mu,account=account)
def scaled(x):
 # Calibration is within the full risk set for this query. No other query enters.
 z=x-x.mean(axis=1,keepdims=True,dtype='f8').astype('f')
 s=np.sqrt(np.einsum('ij,ij->i',z,z,dtype='f8')/x.shape[1]).clip(1.e-7)
 z/=(2*s.astype('f')[:,None]);z=2*np.arcsinh(z.astype('f8')).astype('f')
 return z
def fields(model,w):
 # Padded dense GEMM makes singleton and batched inference use the same row kernels.
 def dense(a,b):
  x=np.zeros((BATCH,a.shape[1]),'f');x[:len(a)]=a
  return (x@b.T)[:len(a)]
 valid=(np.diff(w.indptr)>0)[:,None]
 b=scaled(w@model.kb-model.back)*valid
 yield 'kernel',b
 def project(key):
  if key not in model.emb:return np.zeros_like(b)
  d,r=model.emb[key];q=w@d-model.mu@d
  z=scaled(dense(q,r))*valid
  z[:,~(r!=0).any(1)]=0.
  return z
 raw_=project('raw');r=project('residual')
 yield 'raw',raw_
 yield 'residual',r
 yield 'plus',b+.5*r
 yield 'raw_plus',b+.5*raw_
 for tag in ('tissue','location','rna'):
  if tag in model.emb:yield tag,project(tag)
 p,q=model.prior['archive'],model.prior['context']
 yield 'prior0',np.broadcast_to(p,b.shape)
 yield 'prior',np.broadcast_to(q,b.shape)
 yield 'old',p+b
 yield 'target',q+b
 yield 'conditional',p+b+.5*r
 yield 'both',q+b+.5*r
 for tag in ('swap1','swap2','swap3'):
  s=b+.5*project(tag)
  yield tag,s
  yield 'both_'+tag,model.prior[tag]+s
def rank(model,w):
 for name,value in fields(model,w):
  check(np.isfinite(value).all())
  yield name,model.risk[greatest(value,WIDE)].astype('i2')
def make(model,w):
 n=w.shape[0]
 output={key:np.empty((n,WIDE),'i2')for key in METHODS if key!='rna'or key in model.emb}
 for i in range(0,n,BATCH):
  sl=slice(i,i+BATCH)
  for k,data in rank(model,w[sl]):output[k][sl]=data
  if i and i%(BATCH*20)==0:log('ranked',i,n,'peak',status())
 return output
def verify(model,w,ranks):
 ix=np.random.default_rng(4107).choice(w.shape[0],9,replace=False)
 count=correct=0
 for i in ix:
  for k,v in rank(model,w[i:i+1]):
   count+=v.size;correct+=int((v[0]==ranks[k][i]).sum())
   if not np.array_equal(v[0],ranks[k][i]):log('drift',int(i),k,np.flatnonzero(v[0]!=ranks[k][i]).tolist())
 check(count==correct,('one at a time',count,correct))
 return dict(positions=count,exact=correct,probes=ix.tolist())
def protocol():
 return {p.name:sha(p)for p in (HERE_HPA/'PLAN.md',HERE_HPA/'atlas.py',HERE_HPA/'opportunity.py',Path(__file__),
     HERE2/'registered.py',EXPOSURE/'matched18.py',EXPOSURE/'historical.py')}
def forecast(date,late=None,probe=False):
 c=dated(date)if date in TEST else cut(date)
 mol=molecules(c,late)
 if probe:mol.v=mol.v[:97];mol.x=mol.x[:97]
 model=setup(c)
 w=chemical(mol.v,mol.x,mol.columns,model.d)
 log('scoring',len(mol.v),date,'MiB',status(),'absent',int((np.diff(w.indptr)==0).sum()))
 result=make(model,w)
 check(all(np.all(c.history.risk[v])and(v.min()>=0)for v in result.values()))
 test=verify(model,w,result)
 log(test,'peak',status())
 if probe:return
 raw.room(sum(x.nbytes for x in result.values())+2**20)
 path=H/((late or date)+'_ranks.npz')
 save(path,**result,axis=AX,rows=mol.ix,ids=mol.ids,date=date)
 note(path.with_suffix('.json'),dict(date=date,panel=late,rows=len(mol.ix),test=test,code=protocol(),axis=AX,
   cut=c.manifest,history=TRAIN,chemistry=mol.ref,files=sha(path),account=model.account,
   inactive=int((np.diff(w.indptr)==0).sum()),atlas=sha(H/(date+'_atlas.json')),prior=sha(H/(date+'_opportunity.json'))))
 log('sealed',date,path.name,sha(path),'peak',status())
if __name__=='__main__':
 if '--probe'in sys.argv:forecast('2021_04',probe=True)
 else:
  for date in sys.argv[1:]or TEST:
   check(date in TEST)
   forecast(date)

