"""Historical fragment effects under matched assay contexts and receptor controls.

Each chemical feature has its own sufficient statistics. Only the columns
requested by a query are needed. Training uses no submitted query outcomes,
and changing or reordering the set of queries cannot change a prediction.
"""
from study_priors18 import *
import study_priors18 as study
from scipy.sparse import hstack
ARMS=('stereo','features')
FROOT=RUN/'inputs/fixed'if ON_CX3 else OUT/'fragment'
SROOT=FROOT if ON_CX3 else OUT/'direction'
FRAG=FROOT/'fragment18.npz';SCOPE=SROOT/'scope18.npz'
HASH0={'fragment18.npz':'6200314da4ddddc4557c655526482486afcd6e607bdcae5047be6f8446fb6dbc',
 'scope18.npz':'d75cd7ff9e9bfc70340b5d3f25b6de960d4f02f839a2eb148bae0c370d5bf067'}
SEED=596043;CONTROL=36327
EXT=32;W0=W;NEW_W=W0+EXT
def compact(m):
 a=m.tocsr().astype('f',copy=False);a.eliminate_zeros();a.sort_indices();return a
def tokens(name):
 with np.load(FRAG,allow_pickle=False)as z:
  receipt=json.loads(str(z['receipt']))
  assert receipt['identity']['size']==H and receipt['identity']['rdkit']=='2024.03.4'
  df=z[name+'_df'];vocab=z[name+'_vocab']
  assert np.all(vocab[1:]>vocab[:-1])and len(df)==len(vocab)
  sizes=np.where(df<=16384,df,0)
  ptr=np.r_[0,np.cumsum(sizes)].astype('i4')
  values=np.empty(ptr[-1],'i4')
  for b in range(0,len(values),2**20):
   word=np.column_stack([z[f'{name}_d_{b}_{i}']for i in range(4)])
   v=np.cumsum(word.view('<i4').ravel(),dtype='i4')
   values[b:b+len(v)]=v
  cnt=z[name+'_count']
  assert len(values)==len(cnt)and values.min()>=0 and values.max()<H
  x=csr_matrix((1.+.25*np.log(cnt.astype('f')),values,ptr),shape=(len(df),H))
  assert x.has_canonical_format
  id0=z[name+'_id'];ln=z[name+'_length'];tf=z[name+'_tf']
  assert len(ln)==N and len(id0)==len(tf)==ln.sum()
  # Normalize within a query using only observed marginal support. Every
  # donor term contributes exactly as if the full vocabulary were present.
  w=np.log((H+1.)/(df[id0]+.5)).clip(0.,10.)*(1.+.25*np.log(tf.astype('f')))
  w*=sizes[id0]>0
  q=compact(csr_matrix((w.astype('f'),id0,np.r_[0,np.cumsum(ln)].astype('i4')),shape=(N,len(df))))
  q=norm(q)
  assert q.has_canonical_format
 return x,q,df,vocab
def center(z,g,n):
 return z-(np.bincount(g,weights=z,minlength=len(n))/n)[g]
def history(p):
 d=p['assay_doc'];t=p['assay_t'];e=p['assay_e'];lig=p['assay_lig']
 src=p['assay_source'];px=p['assay_px'];y=p['assay_y'].astype('d')*2.-1.
 target,cell=np.unique((d.astype('i8')*TGT+t)*2+e,return_inverse=True);cell=cell.ravel()
 contrast=np.unique((d.astype('i8')*H+lig)*2+e,return_inverse=True)[1].ravel()
 n=np.bincount(cell);m=np.bincount(contrast)
 assert np.all(t==(target[cell]//2)%TGT)
 assert len(np.unique(cell*H+lig))==len(lig)
 order=np.argsort(cell,kind='stable')
 # Shuffle whole measured-response vectors among ligands of the same
 # document, target and endpoint. Preserve composition and assay count.
 shuffled=order.copy()
 seq=np.random.default_rng(SEED).random(len(d));shuffled[order]=np.lexsort((seq,cell))
 assert np.array_equal(cell[shuffled],cell)and np.array_equal(src[shuffled],src)
 assert np.array_equal(np.bincount(cell,weights=y),np.bincount(cell,weights=y[shuffled]))
 u=np.where(np.isfinite(px),.64*y+.36*np.tanh((px-6.)/.95),y)
 assert np.isfinite(u).all()
 mass=1./np.sqrt(1.+n/16.);restricted=mass[cell]
 weight=(m[contrast]>1)/np.sqrt(1.+m[contrast]/8.)*restricted
 effect=dict(series=center(u,cell,n),series_null=center(u[shuffled],cell,n),
   selectivity=center(u,contrast,m),selectivity_null=center(u[shuffled],contrast,m))
 support=dict(cells=len(n),varying_cells=int((n>1).sum()),variable_assays=int((n[cell]>1).sum()),
   measured_multi=int((m[contrast]>1).sum()),multi_ligand_contexts=int((m>1).sum()),
   moved=int((shuffled!=np.arange(len(d))).sum()),changed=int((y[shuffled]!=y).sum()),
   seed=SEED,assignment=digest(shuffled),responses=digest(u))
 return dict(lig=lig,t=t,cell=cell,document=d,response=u,w=restricted,weight=weight,num=n,
   n=m[contrast],mass=mass,T=((target//2)%TGT).astype('i4'),**effect),support
def permuted_kernel(info,t):
 idx=info['neighbors'];w=info['transfer']
 assert idx.shape==w.shape==(TGT,12)
 support=np.bincount(t,minlength=TGT)
 classes=np.where(support>0,np.floor(np.log2(support.clip(1))),-1)
 perm=np.arange(TGT);rng=np.random.default_rng(CONTROL)
 for b in np.unique(classes):
  items=np.flatnonzero(classes==b)
  if len(items)<2:continue
  x=rng.permutation(items);perm[x]=np.roll(x,1)
 ids=np.repeat(np.arange(TGT),12);weights=w.ravel()
 # Restrict both maps to the same edges. A donor remapped onto the receiver
 # would leak direct evidence into the control. Remove that edge in both.
 src=idx.ravel();dst=perm[src]
 ok=(ids!=src)&(ids!=dst)&(src!=dst)&(support[src]>0)&(weights>0)
 assert np.array_equal(classes[src],classes[dst])
 a,b=[norm(sparse(ids[ok],col[ok],weights[ok],(TGT,TGT)))for col in (src,dst)]
 np.testing.assert_allclose(a.sum(1).A1,b.sum(1).A1,rtol=1.e-5)
 assert not a.diagonal().any()and not b.diagonal().any()and a.nnz==b.nnz
 return a,b,dict(edges=int(ok.sum()),rows=np.count_nonzero(a.sum(1).A1),shuffle=digest(perm),seed=CONTROL)
def moments(x,h):
 # Rows of x are fragments. Columns are historical ligands. For fragment f,
 # z_ft is its within-series covariance with the observed response on target t.
 # v_ft is its within-series sum of squares. No independent association can
 # be inferred where a fragment never varies inside an assay series.
 lig,t,c,n=h['lig'],h['t'],h['cell'],h['num']
 def aggregate(matrix,values):
  return compact(matrix@sparse(lig,t,values,(matrix.shape[1],TGT)))
 size=x.shape[1];w=h['w'];weight=h['weight']
 freq=aggregate(x,w);direct=aggregate(x,w*h['response'])
 # Compute differences of nearly identical large support moments in
 # float64 so a nonvarying fragment has zero series information.
 ss=x.astype('d');ss.data**=2
 variance=ss@csr_matrix((w,(lig,t)),shape=(size,TGT))
 paired=aggregate(ss,weight*(1.-1./h['n']))
 del ss;gc.collect()
 z=x@csr_matrix((np.ones(len(lig),'d'),(lig,c)),shape=(size,len(n)))
 z.data**=2
 correction=z@csr_matrix((h['mass']/n,(np.arange(len(n)),h['T'])),shape=(len(n),TGT))
 variance=compact(variance-correction)
 assert variance.data.min(initial=0)>-1.e-6
 variance.data[variance.data<1.e-6]=0.
 variance.eliminate_zeros()
 del z,correction;gc.collect()
 out=dict(freq=freq,direct=direct,variance=variance,paired=paired)
 for key in ('series','series_null','selectivity','selectivity_null'):
  w0=w if key.startswith('series')else weight
  out[key]=aggregate(x,w0*h[key])
 return out

def scale_by(a,b,prior):
 # Multiplication by the nonzero support mask discards numerical residuals
 # for fragments with exactly zero variance.
 m=b.copy();m.data=1./(m.data+prior)
 return compact(a.multiply(m))
def profiles(stat,h):
 freq=stat['freq'];v=stat['variance'];paired=stat['paired']
 f=freq.copy();f.data=np.log1p(f.data)
 active=scale_by(stat['direct'],freq,3.)
 rows=np.repeat(np.arange(freq.shape[0]),np.diff(freq.indptr))
 counts=np.bincount(h['t'],weights=h['w'],minlength=TGT)
 expected=freq.sum(1).A1[rows]*counts[freq.indices]/counts.sum()
 positive=freq.copy();positive.data=np.log((freq.data+.20)/(expected+.20)).clip(0.,10.).astype('f')
 positive.eliminate_zeros()
 co=compact(positive+.67*positive.multiply(active))
 out=dict(freq=f,direct=active,overlap=positive,nomination=co)
 for stem,denom in [('series',v),('selectivity',paired)]:
  observed=denom.copy();observed.data=observed.data/(observed.data+1.5)
  out[stem+'_support']=observed
  for j in (stem,stem+'_null'):
   out[j]=scale_by(stat[j],denom,2.5)
 return out

def nominate(projections,rows,old,eligible):
 new=[];q=np.arange(len(rows))
 occupied=np.broadcast_to(~eligible,(len(rows),TGT)).copy()
 r,c=np.where(old>=0);occupied[r,old[r,c]]=True
 for qr,stats in projections.values():
  score=(qr[rows]@stats['nomination']).toarray()
  new.append(first_unique(score,occupied,EXT//2))
 output=np.column_stack(new)
 validate(output,eligible,pad=True)
 return output
def table_at(m,rr,tt):return np.asarray(m[rr,tt]).ravel().astype('f')
def project(projections,kernels,rows,ids):
 rr,jj=np.where(ids>=0);tt=ids[rr,jj]
 data=[];names=[];tags=[]
 for name,(qr,stats)in projections.items():
  q=qr[rows]
  def field(tag,key,x):
   assert len(x)==len(rr)and np.isfinite(x).all()
   names.append(name+'_'+key);tags.append(tag)
   data.append(x.astype('f2'))
  for feature in ('freq','overlap','direct','nomination'):
   z=q@stats[feature]
   field('pooled',feature,table_at(z,rr,tt))
   if feature=='nomination':
    field('pooled','relative',table_at(z,rr,tt)/(.05+z.max(1).toarray().ravel()[rr]))
  for key in ('series','selectivity'):
   h=q@stats[key+'_support']
   w=table_at(h,rr,tt)
   field('pooled',key+'_support',w)
   for suffix in ('','_null'):
    kind=key+suffix
    v=q@stats[kind]
    score=table_at(v,rr,tt)
    field(kind,kind,score)
    field(kind,kind+'_norm',score/(.08+w))
    if suffix:continue
    for tag,adj in zip(('biological','shuffled'),kernels):
     # Left multiplication by the receiver map keeps receptor roles visible.
     # Each row uses the same tested neighbours as the matched support control.
     mass=table_at(adj@h.T,tt,rr)
     effect=table_at(adj@v.T,tt,rr)
     field(tag,key+'_'+tag+'_support',mass)
     field(tag,key+'_'+tag+'_effect',effect)
     field(tag,key+'_'+tag+'_norm',effect/(.08+mass))
 x=np.column_stack(data)
 assert len(set(names))==len(names)and x.shape==(len(rr),54)
 assert np.isfinite(x).all()
 return x,np.asarray(tags),np.asarray(names)
def checkpoint(folder,name,vocab,df,stat):
 fields=dict(vocabulary=vocab,df=df,shape=np.asarray(stat['freq'].shape))
 for key,m in stat.items():
  fields[key+'_offset']=m.indptr;fields[key+'_row']=m.indices;fields[key+'_value']=m.data
 path=folder/(name+'.npz')
 atomic(path,lambda f:np.savez_compressed(f,**fields))
 with np.load(path,allow_pickle=False)as z:
  for k in fields:np.testing.assert_array_equal(fields[k],z[k])
 return path
def raw_evidence(p,nominees,rows,folder):
 start=time.time()
 for src in [FRAG,SCOPE]:assert sha(src)==HASH0[src.name]
 h,counts=history(p)
 info=read(SCOPE,'neighbors','transfer')
 forward,null,control=permuted_kernel(info,h['t']);adj=(forward,null)
 log('series groups',counts,control)
 retained={};paths=[];proj={}
 for name in ARMS:
  x,q,df,vocab=tokens(name)
  assert x.shape==(len(df),H)and q.shape==(N,len(df))
  log('ready postings',name,int(x.nnz),int(q.nnz),round(time.time()-start,1))
  table0=moments(x,h);params=profiles(table0,h)
  retained[name]={key:int(v.nnz)for key,v in params.items()}
  del table0,x;gc.collect()
  proj[name]=(q,params)
  paths.append(checkpoint(folder,name,vocab,df,params))
  log('prepared profiles',name,retained[name],round(time.time()-start,1))
 path=folder/'kernels.npz'
 put(path,**{k+'_'+v:getattr(m,v)for k,m in zip(('receiver','shuffle'),adj)for v in ('data','indices','indptr')})
 paths.append(path)
 # Preserve all original training slates. Add disjoint inference-only slots
 # for each chemical representation and retain the exact old candidate order.
 z0=study.build(p,nominees,rows)
 base=digest(z0['ids']);old=z0['ids']
 raw_digest=digest(z0['x'])
 del z0;gc.collect()
 extension=[]
 for start0 in range(0,len(rows),384):
  sl=slice(start0,start0+384)
  extension.append(nominate(proj,rows[sl],old[sl],p['eligible']))
 extra=np.full((N,EXT),-1,'i2');extra[rows]=np.vstack(extension)
 previous=study.W
 try:
  study.W=NEW_W
  z=study.build(p,np.column_stack((nominees,extra)),rows)
 finally:study.W=previous
 assert np.array_equal(z['ids'][:,:W0],old)
 addr=np.where(z['ids']>=0)[1]<W0
 assert digest(z['x'][addr])==raw_digest
 keep=np.isin(z['group'],['base','single','multi'])
 z['x']=np.ascontiguousarray(z['x'][:,keep])
 z['names']=z['names'][keep];z['group']=z['group'][keep]
 log('nominations',int(np.sum(extra>=0)),'seconds',round(time.time()-start,1))
 pieces=[]
 for start0 in range(0,len(rows),512):
  sl=slice(start0,start0+512)
  data,labels,names=project(proj,adj,rows[sl],z['ids'][sl])
  pieces.append(data)
  if start0%4096==0:log('project',start0,round(time.time()-start,1))
 x=np.vstack(pieces);del pieces
 pick=np.array([len(rows)-1,0,len(rows)//2])
 again=nominate(proj,rows[pick],old[pick],p['eligible'])
 np.testing.assert_array_equal(again,extra[rows[pick]])
 check=project(proj,adj,rows[pick],z['ids'][pick])[0]
 ref=np.vstack([x[z['offset'][j]:z['offset'][j+1]]for j in pick])
 np.testing.assert_array_equal(check,ref)
 z['x']=np.column_stack((z['x'],x))
 z['group']=np.r_[z['group'],labels];z['names']=np.r_[z['names'],names]
 assert z['x'].shape==(z['offset'][-1],len(z['names']))and len(np.unique(z['names']))==len(z['names'])
 z['config'].update(series=counts,permutation=control,features=retained,previous_ids=base,
    previous_features=raw_digest,fixture_rows=rows[pick].tolist(),probe=digest(ref),
    trained_width=K,reported_width=NEW_W,additional=int(np.sum(extra>=0)),
    checkpoints={path.name:sha(path)for path in paths})
 log('evidence complete',z['x'].shape,round(time.time()-start,1))
 return z

