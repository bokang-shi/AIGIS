"""Candidate-independent temporal retrieval and historical response features.

All feature values are marginal functions of one molecule, one nominated
protein and an earlier training bank. The future measurement roster and
responses do not enter the molecular profiles, masks or nomination scores.
"""
from series_full18 import *
import fragment_priors18 as marginal

from scipy.sparse import diags
from scipy.special import expit
NOM=(64,16,16,32);K=sum(NOM);TOPK=24
BLOCK=256;CUTOFF=3
MODES=('precise','spread','broad','stereo','features','core')
PANEL_TYPES=('single','multiple')
BASIS=('direct','study','fragments','biochem','permuted','protein','scrambled','assay')
REFERENCES=('ligand','article','fragment','protein','scrambled','blend')
def centered(x,g):
 total=np.bincount(g,weights=x)
 return x-total[g]/np.bincount(g)[g]
def sparse(i,j,v,shape):
 a=csr_matrix((np.asarray(v,'f'),(i,j)),shape=shape)
 a.sum_duplicates();a.eliminate_zeros();a.sort_indices()
 return a
def norm(m):
 out=m.multiply((1./m.sum(1).A1.clip(1.e-12))[:,None]).tocsr()
 out.eliminate_zeros()
 return out
def binary(x):
 y=x.copy();y.data.fill(1.)
 return y
def cell_ids(values):return np.unique(values,return_inverse=True)[1].ravel()
def lookup(x,r,t):return np.asarray(x[r,t]).ravel().astype('f')
def reduce_support(h,slot):
 a=h['assay_group'];sel=h['matched_panel'];lig=h['lig'];t=h['t']
 ct,first,g=np.unique(a,return_index=True,return_inverse=True);g=g.ravel()
 n=np.bincount(g);m=cell_ids(sel);r=np.bincount(m)[m]
 assert np.all(t==t[first[g]])and np.all(h['ep']==h['ep'][first[g]])
 assert np.unique(g.astype('i8')*len(h['eligible_donor'])+lig).size==len(g)
 # One-sided bounds affect the observed label and censor indicators only.
 # Only exact observations contribute numerical response magnitudes.
 y=h['y'];sign=2.*y-1.;z=np.zeros(len(y),'d');exact=h['exact']
 z[exact]=np.tanh((h['value'][exact]-6.)/1.25)
 u=np.where(exact,.65*sign+.35*z,.65*sign)
 weights=1./np.sqrt(1.+n/20.)
 random=np.random.default_rng(911341+slot).random(len(y))
 order=np.argsort(g,kind='stable');shuffle=np.empty_like(order)
 shuffle[order]=np.lexsort((random,g))
 assert np.array_equal(g[shuffle],g)and np.array_equal(np.bincount(g,weights=y),np.bincount(g,weights=y[shuffle]))
 raw=weights[g]
 a0=dict(lig=lig,t=t,cell=g,num=n,n=r,T=t[first],mass=weights,w=raw,
  response=u,weight=raw*(r>1)/np.sqrt(1.+r/8.),
  series=centered(u,g),series_null=centered(u[shuffle],g),
  selectivity=centered(u,m),selectivity_null=centered(u[shuffle],m))
 stats=dict(assay_groups=len(n),multiple_ligands=int((n>1).sum()),multiple_receptors=int((r>1).sum()),
   assays_permuted=int(np.sum(shuffle!=np.arange(len(y)))),response_changes=int(np.sum(y[shuffle]!=y)),shuffle=digest(shuffle),
   seed=911341+slot,exact=int(exact.sum()),censored=int((~exact).sum()))
 return a0,z.astype('f'),stats
def training(split):
 if split.get("wide",False):return training_full(split)
 keys=('doc','lig','t','ep','year','assay_group','matched_panel','exact','limit','value','bound','y')
 # These all come from the signed historical packet. The later panel is
 # never opened here. In a historical episode keep only prior event IDs.
 tr=split['train'];idx=split['donors']
 with np.load(SOURCE,allow_pickle=False)as f:
  h={k:f[k][tr]for k in keys}
  h['eligible']=f['eligible']
 h['lig']=np.searchsorted(idx,h['lig'])
 assert h['year'].max()<split['meta']['start']and h['year'].min()>=1900
 assert np.array_equal(np.unique(h['lig']),np.arange(len(idx)))
 assert np.array_equal(np.isfinite(h['value']),h['exact'])and np.array_equal(h['limit']==0,h['exact'])
 assert np.all((h['bound']-6.)*(2.*h['y']-1.)>=-1.e-5)
 assert not np.any((h['limit']>0)&(h['y']!=1))and not np.any((h['limit']<0)&(h['y']!=0))
 h['eligible_donor']=idx
 return h
def programs(split):
 h=training(split)
 raw,potency,stats=reduce_support(h,min(5,split['meta']['slot']))
 t=h['t'];lig=h['lig'];y=h['y'].astype('f');e=h['exact'].astype('f')
 docs=cell_ids(h['doc']);d=int(docs.max()+1);n=len(split['donors'])
 m=np.ones(len(y),'f')
 ltp=sparse(lig,t,m,(n,TGT));count=lookup(ltp,lig,t)
 # Multiple assays for one molecule and target have unit total membership.
 def mean(v):return sparse(lig,t,v/count,(n,TGT))
 direct=dict(mass=binary(ltp),active=mean(y),weak=mean(1.-y))
 assay=dict(exact=mean(e),censored=mean(1.-e),qresponse=mean(potency),
   affinity=mean((h['ep']!=2).astype('f')),lower=mean((h['limit']>0).astype('f')),
   upper=mean((h['limit']<0).astype('f')),recent=mean(np.nan_to_num(np.exp((h['year']-split['meta']['start'])/8.))))
 residual={k:mean(raw[k])for k in ('series','series_null','selectivity','selectivity_null')}
 # A donor is split equally over its historical studies. A document's
 # mixture weights retain single-target support and are normalized per paper.
 study=binary(sparse(lig,docs,m,(n,d)))
 w=sparse(docs,t,1./count,(d,TGT))
 pa=sparse(docs,t,y/count,(d,TGT))
 obs=np.diff(w.indptr)
 total=w.copy();total.data=total.data**.72
 total=norm(total)
 joint=total.multiply(pa.multiply(ltp_inverse(w))).tocsr()
 sw=total-joint
 layers={}
 for tag,use in zip(PANEL_TYPES,[obs==1,obs>1]):
  layers[tag]={key:mat.multiply(use[:,None]).tocsr()for key,mat in [('mass',total),('active',joint),('weak',sw)]}
 population=direct['mass'].sum(0).A1
 eligible=h['eligible']
 slots=dict(mass=population,documents=binary(w).sum(0).A1,
   active=direct['active'].sum(0).A1,weak=direct['weak'].sum(0).A1,
   exact=assay['exact'].sum(0).A1,rate=(direct['active'].sum(0).A1+1.)/(population+2.))
 stats.update(earliest=int(np.nanmin(h['year'])),latest=int(np.nanmax(h['year'])),studies=d,sole=int((obs==1).sum()),
   measured_cells=int(direct['mass'].nnz),supported=int((population>0).sum()),direct_output=int(((population>0)&eligible).sum()))
 if split.get('wide',False):
  stats['numeric_values']=stats.pop('exact');stats['sign_only']=stats.pop('censored')
 return dict(raw=raw,direct=direct,interval=assay,centered=residual,document=norm(study),layers=layers,slots=slots,
  eligible=eligible,stats=stats)
def ltp_inverse(m):
 y=m.copy();y.data=1./y.data
 return y
def receiver(split,counts):
 z=read(SOURCE,'core_ix','core_value','regional_ix','regional_value')
 rng=np.random.default_rng(231801+min(5,split['meta']['slot']))
 # Same nonzero weights and numbers of directly supported sources. Rotate
 # the donor identities within support bins. Never map a donor onto self.
 degree=np.floor(np.log2(counts.clip(1))).astype('i4')
 degree[counts==0]=-1
 perm=np.arange(TGT)
 for b in np.unique(degree):
  cols=np.flatnonzero(degree==b)
  if len(cols)>1:
   w=rng.permutation(cols);perm[w]=np.roll(w,1)
 graphs={};info={}
 for name in ('core','regional'):
  ids=z[name+'_ix'];w=z[name+'_value']
  c=perm[ids];r=np.arange(TGT)[:,None]
  use=(ids!=r)&(c!=r)&(ids!=c)&(counts[ids]>0)&(w>1.e-5)
  use&=np.cumsum(use,axis=1)<=24
  i,j=np.where(use)
  real=ids[i,j];null=c[i,j]
  assert np.array_equal(degree[real],degree[null])
  maps=[]
  for donor in (real,null):
   v=sparse(i,donor,w[i,j]**1.6,(TGT,TGT))
   maps.append(norm(v))
  np.testing.assert_allclose(maps[0].sum(1).A1,maps[1].sum(1).A1,atol=2.e-6)
  assert maps[0].nnz==maps[1].nnz and all(not m.diagonal().any()for m in maps)
  graphs[name]=(maps,np.where(use,w,0.).max(1))
  info[name]=dict(links=len(real),receivers=int(np.sum(use.any(1))),permutation=digest(perm))
 return graphs,info
def fragments(name,split,h):
 extract=full_terms if split.get('wide',False)else trial_terms
 d,q,df,length,meta=extract(name,split)
 eligible=df>=CUTOFF
 d=d[:,eligible].astype('f');q=q[:,eligible].astype('f')
 assert np.array_equal(np.bincount(d.indices,minlength=d.shape[1]),df[eligible])
 d.data=1.+.25*np.log(d.data)
 weight=np.log((d.shape[0]+1.)/(df[eligible]+.5)).clip(0.,10.)
 q.data=(1.+.25*np.log(q.data))*weight[q.indices].astype('f')
 coverage=np.diff(q.indptr)/length.clip(1)
 q=norm(q)
 table0=marginal.moments(d.T.tocsr(),h)
 profiles=marginal.profiles(table0,h)
 meta.update(df_min=CUTOFF,columns_kept=int(eligible.sum()),ligands=int(d.shape[0]),stored={k:int(v.nnz)for k,v in profiles.items()})
 return (q,profiles,coverage.astype('f')),meta

def sparse_scores(bank,rows,n):
 # Six ligand pools, two different widths of the mean five-fingerprint
 # affinity, one radius-two weighted and three unfolded representations.
 mixtures=(.34,.10,.19,.16,.14,.07)
 result={};stats={};mix=None
 for j,(name,gamma)in enumerate(zip(MODES,(34.,12.,25.,14.,14.,10.))):
  if j<3:
   k=1 if j==2 else 0
   v=bank['binary_sim'][rows,k];idx=bank['binary_id'][rows,k]
  else:
   v=bank[name+'_sim'][rows];idx=bank[name+'_id'][rows]
  valid=idx>=0
  w=np.exp(gamma*(v-v[:,:1]))*valid
  i,t=np.where(valid)
  a=norm(sparse(i,idx[i,t],w[i,t],(len(rows),n)))
  result[name]=a
  stats[name+'_max']=v[:,0]
  stats[name+'_delta']=v[:,0]-v[:,1]
  stats[name+'_tail']=v[:,0]-v[:,min(15,v.shape[1]-1)]
  stats[name+'_density']=np.log1p(valid.sum(1))
  stats[name+'_concentration']=a.multiply(a).sum(1).A1
  if mix is None:mix=a*mixtures[j]
  else:mix+=a*mixtures[j]
 mix=norm(mix);mix.sort_indices()
 stats['mixture_concentration']=mix.multiply(mix).sum(1).A1
 return result,mix,stats
def restricted(matrix,eligible,support,k,seen=None):
 # Use the historical support order only to fill an undersubscribed list.
 # Ties are resolved by the frozen target axis. No cohort statistics enter.
 score=np.where(matrix>0.,matrix,-2.+support[None,:])
 score[:,~eligible]=-np.inf
 if seen is not None:score[seen]=-np.inf
 order=np.argsort(-score,kind='stable',axis=1)[:,:k]
 assert np.all(np.isfinite(take(score,order)))
 return order.astype('i2')
def nominations(raw,eligible,support):
 real=raw['protein'];control=raw['scrambled']
 source=[raw['ligand'],raw['article'],raw['fragment'],np.maximum(real,control)]
 m=len(real);occupied=np.zeros((m,TGT),bool);parts=[]
 for matrix,k in zip(source,NOM):
  chosen=restricted(matrix,eligible,support,k,occupied)
  occupied[np.arange(m)[:,None],chosen]=True
  parts.append(chosen)
 ids=np.column_stack(parts);validate(ids,eligible)
 refs=np.stack([restricted(raw[k],eligible,support,TOPK)for k in REFERENCES],axis=1)
 return ids,refs
def ratio(x):
 a=np.max(x,axis=1,keepdims=True)
 return x/a.clip(1.e-8)
def gather(a,ix,rows):
 if isinstance(a,csr_matrix):return np.asarray(a[rows,ix.ravel()]).reshape(ix.shape).astype('f')
 if a.ndim==1:return a[ix].astype('f')
 return take(a,ix).astype('f')
def role_block(db,graphs,profiles,bank,rows,n,extras=None):
 # Each molecule is processed marginally, independent of any other scored
 # molecule. All scores are available before the optional native IDs are read.
 votes,mix,context=sparse_scores(bank,rows,n)
 eligible=db['eligible'];support=np.log1p(db['slots']['mass'])
 support=support/support.max().clip(1.)
 current=norm(mix@db['document'])
 base={k:(mix@mat).tocsr()for k,mat in db['direct'].items()}
 article={p:{key:(current@mat).tocsr()for key,mat in part.items()}for p,part in db['layers'].items()}
 raw_mass=base['mass'].toarray()
 raw_active=base['active'].toarray()
 r=.76*raw_active+.24*raw_mass
 article_active=article['single']['active']+article['multiple']['active']
 article_mass=article['single']['mass']+article['multiple']['mass']
 a=(.76*article_active+.24*article_mass).toarray()
 bar={}
 for name,(q,stat,cov)in profiles.items():
  bar[name]=(q[rows]@stat['nomination']).toarray()
  context[name+'_coverage']=cov[rows]
 f=.5*(bar['stereo']+bar['features'])
 transferred={};signals=[]
 for arm in range(2):
  layers=[]
  for kind,(maps,peak)in graphs.items():
   tr=maps[arm]
   p=(base['mass']@tr.T).tocsr()
   v=(base['active']@tr.T).tocsr()
   doc=(article_mass@tr.T).tocsr()
   b=(.76*v+.24*p).toarray()*peak[None,:]
   layers.append(b)
   transferred[(arm,kind)]=(p,v,doc,b,peak)
  signals.append(.5*(layers[0]+layers[1]))
 raw=dict(ligand=r,article=a,fragment=f,protein=signals[0],scrambled=signals[1],
          blend=.58*ratio(r)+.22*ratio(a)+.14*ratio(f)+.06*ratio(signals[0]))
 ids,refs=nominations(raw,eligible,support)
 # A pointwise scorer can also report evidence for proposals made by an
 # upstream model. Such proposals never influence the learned donor slates.
 if extras is not None:
  extra=extras[rows];validate(extra,eligible,pad=True)
  ids=np.column_stack((ids,extra))
 valid=ids>=0;ix=np.maximum(ids,0).astype('i4')
 rc=np.repeat(np.arange(len(ids)),ix.shape[1])
 features=[];names=[]
 def add(group,key,values,transform=1.):
  val=gather(values,ix,rc)
  if transform is not None:val=np.arcsinh(val*transform)
  names.append(group+'/'+key);features.append(val)
 def relative(group,key,m):
  add(group,key+'_relative',ratio(m),None)
  context[group+'_'+key+'_peak']=np.max(m,axis=1)
 for k,v in db['slots'].items():
  if k=='exact':group='assay'
  else:group='direct'
  add(group,'historical_'+k,v,None if k=='rate'else 1.)
 for name,mat in votes.items():
  for k,tab in db['direct'].items():
   a0=(mat@tab).tocsr()
   add('direct',name+'_'+k,a0,100.)
   if k=='mass':relative('direct',name+'_vote',a0.toarray())
 for k,mat in base.items():add('direct','mixture_'+k,mat,100.)
 add('direct','joint_ratio',raw_active/(raw_mass+.003),None)
 relative('direct','joint',r)
 add('direct','pseudoactive',r,100.)
 # Donors measured on many proteins receive one unit over their entire panel.
 balance=norm(db['direct']['mass'])
 add('direct','panel_balanced',mix@balance,100.)
 add('direct','active_balanced',mix@norm(db['direct']['active']),100.)
 # Nearest observed score and nearest active and weak evidence in each bank.
 # This uses the per-target maximum affinity, not the number of occurrences.
 for source,arm in (('binary',0),('stereo',None)):
  active=bank[source+'_id'][rows];sim=bank[source+'_sim'][rows]
  if arm is not None:active=active[:,arm];sim=sim[:,arm]
  ok=active>=0;hits=np.where(ok,active,0)
  for field in ('active','weak'):
   mat=db['direct'][field]
   dist=mat[hits.ravel()].tocsr()
   ii,tt=dist.nonzero()
   qid,rank=np.divmod(ii,hits.shape[1]);observed=ok[qid,rank]
   best=np.zeros_like(r)
   np.maximum.at(best,(qid[observed],tt[observed]),sim[qid[observed],rank[observed]])
   add('direct',source+'_peak_'+field,best,None)
   add('direct',source+'_gap_'+field,best-sim[:,:1],None)
 # Absolute document support and paper-level concentration remain available
 # even for a study with only one measured target.
 context['document_concentration']=current.multiply(current).sum(1).A1
 for arm,tables in article.items():
  for key,mat in tables.items():add('study',arm+'_'+key,mat,100.)
  relative('study',arm,tables['mass'].toarray())
 add('study','absolute_mass',article_mass,100.)
 add('study','absolute_active',article_active,100.)
 relative('study','aggregate',a)
 add('study','reduction',current.multiply(current)@binary(db['layers']['multiple']['mass']),100.)
 for key,mat in db['interval'].items():add('assay','history_'+key,mix@mat,100.)
 for key,mat in db['centered'].items():
  group='permuted'if key.endswith('_null')else'biochem'
  add(group,'history_'+key.removesuffix('_null'),mix@mat,100.)
 for name,(q,stat,cov)in profiles.items():
  for key,mat in stat.items():
   if key=='nomination':continue
   group='permuted'if key.endswith('_null')else'biochem'if key in ('series','selectivity')else'fragments'
   add(group,name+'_'+key.removesuffix('_null'),q[rows]@mat,20.)
  add('fragments',name+'_nomination',bar[name],10.)
  relative('fragments',name+'_nomination',bar[name])
 for (arm,kind),(p,v,doc,b,peak)in transferred.items():
  group='protein'if arm==0 else'scrambled'
  for k,w in zip(('mass','active','document','agreement','affinity'),(p,v,doc,b,peak)):
   add(group,kind+'_'+k,w,100. if k!='affinity'else 1.)
  relative(group,kind,b)
 assert len(set(names))==len(names)
 tensor=np.stack(features,axis=2).astype('f2')
 tensor[~valid]=0
 context_values=np.column_stack(list(context.values())).astype('f2')
 assert np.isfinite(tensor).all()and np.isfinite(context_values).all()
 return dict(ids=ids,top=refs,context=context_values,X=tensor),dict(features=names,context=list(context),references=list(REFERENCES))
def build_tables(split):
 db=programs(split)
 graphs,metadata=receiver(split,db['slots']['mass'])
 profiles={};stats={}
 for name in ('stereo','features'):
  profiles[name],stats[name]=fragments(name,split,db['raw'])
  gc.collect();log('verified marginal history',name,stats[name]['columns_kept'])
 db.pop('raw')
 return (db,graphs,profiles),dict(programs=db['stats'],transfer=metadata,marginals=stats)

