"""Independent phase XVIII evaluation of reviewed-proteome development predictions.
No model inference or training. Rankings use explicit reviewed row IDs.
"""
from pathlib import Path
import argparse,hashlib,os,csv,json,math
import numpy as np
from collections import defaultdict
from scipy.stats import rankdata

def _read(path,*fields):
 with np.load(path,allow_pickle=False)as z:
  return {k:z[k]for k in (fields or z.files)}
def _avg(x):
 x=np.asarray(x,dtype=float)
 return float(x.mean())if len(x)else np.nan
def _sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for data in iter(lambda:f.read(2**20),b''):h.update(data)
 return h.hexdigest()
def _save(out,rows):
 if not len(rows):return
 p=Path(out);tmp=p.with_suffix('.part'+str(os.getpid()))
 with tmp.open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
  w.writeheader();w.writerows(rows)
 os.replace(tmp,p)

def _roc(y,s):
 """Mann–Whitney probability; ties contribute half. Exact and ranked scores accepted."""
 y=np.asarray(y,dtype=bool);a=int(y.sum());b=len(y)-a
 if a*b==0:return np.nan
 r=rankdata(s,method='average');return float((r[y].sum()-a*(a+1)*.5)/(a*b))
def _pr(y,s):
 """Non-interpolated binary average precision, tying any scores on the same threshold."""
 if not np.any(y):return np.nan
 s=np.asarray(s,dtype='f8')
 o=np.argsort(-s,kind='stable');a=np.cumsum(np.asarray(y)[o]);k=np.flatnonzero(np.r_[np.diff(s[o])!=0,True])
 return float(np.diff(np.r_[0,a[k]])@(a[k]/(k+1))/a[-1])
def _groups(*keys):
 # Labels or row positions never serve as a grouping key.
 for k in keys:
  assert len(k)==len(keys[0])
 u,inv=np.unique(np.rec.fromarrays(list(keys)),return_inverse=True)
 return inv.ravel().astype('i4')
def _partition(ids):
 order=np.argsort(ids,kind='stable')
 return np.split(order,np.flatnonzero(np.diff(ids[order]))+1)
def _sdiv(x,y):
 return np.divide(x,y,out=np.full(np.shape(x),np.nan,dtype='f8'),where=np.asarray(y)!=0)
def _weighted_mean(score,group):
 _,inv=np.unique(group,return_inverse=True);inv=inv.ravel()
 return _avg(np.bincount(inv,weights=score)/np.bincount(inv))
def _top(x,n,T,minimum=10,pad=False):
 if x.ndim!=2 or len(x)!=n or x.shape[1]<minimum or x.dtype.kind not in 'iu':
  raise ValueError("expected a two-dimensional array of integral protein indices, one row per query")
 if x.min()<(-1 if pad else 0) or x.max()>=T:raise ValueError('out-of-universe protein index')
 z=np.sort(x,axis=1)
 if np.any((z[:,:-1]==z[:,1:]) & (z[:,:-1]>=0)):raise ValueError('duplicate protein in top list')
 if pad and np.any((x[:,:-1]<0)&(x[:,1:]>=0)):raise ValueError('padding must be a trailing suffix')
 return x.astype('i4',copy=False)
def _pair_rank(top,q,t):
 # Search exact protein IDs in each query row. An absent pair scores rank zero.
 out=np.empty(len(q),'i4')
 for a in range(0,len(q),100000):
  sl=slice(a,a+100000);m=top[q[sl]]==t[sl,None]
  out[sl]=m.any(1)*(1+m.argmax(1))
 return out
def _query_metrics(n,q,y,r,k=10):
 pos=(y==1);weak=(y==0);active=np.bincount(q[pos],minlength=n)
 b=(r>0)&(r<=k);m=b&pos
 hits=np.bincount(q[m],minlength=n)
 weak_n=np.bincount(q[b&weak],minlength=n)
 # At most one credit per target and rank. Unjudged candidates retain their original rank.
 match=np.zeros((n,k),'u1');match[q[m],r[m]-1]=1
 assert int(hits.sum())==int(match.sum())
 precision=np.cumsum(match,axis=1)/np.arange(1,k+1)
 total=(match*precision).sum(1)
 v=active>0
 return dict(active=active,hits=hits,weak=weak_n,map10=_sdiv(total,np.minimum(active,k)),map10_all=_sdiv(total,active),
             recall10=_sdiv(hits,active),hit1=np.where(v,match[:,0],np.nan),any_hit=np.where(v,hits>0,np.nan))
def _group_auc(y,s,key):
 vals=[];positive=[];negative=[];groups=[]
 _,idx,counts=np.unique(key,return_inverse=True,return_counts=True);idx=idx.ravel()
 keep=np.flatnonzero(counts[idx]>=2)
 for h in _partition(idx[keep]):
  g=keep[h]
  if not len(g):continue
  n=int(y[g].sum())
  if n<=0 or n==len(g):continue
  positive.append(n);negative.append(len(g)-n)
  vals.append(_roc(y[g],s[g]));groups.append(key[g[0]])
 if not len(vals):return dict(mean=np.nan,micro=np.nan,groups=0,opportunities=0,positive=0,weak=0),np.empty(0),np.empty(0,'i4')
 p=np.asarray(positive);w=np.asarray(negative);v=np.asarray(vals)
 return dict(mean=_avg(v),micro=float(v@(p*w)/(p@w)),groups=len(v),opportunities=int(p@w),positive=int(p.sum()),weak=int(w.sum())),v,np.asarray(groups)
def _cluster_boot(x,group,nboot,seed):
 """Rows are observations, columns are methods. Paired bootstrap with whole groups."""
 x=np.asarray(x,dtype='f8');group=np.asarray(group)
 assert x.ndim==2 and len(x)==len(group) and np.isfinite(x).all()
 _,ix=np.unique(group,return_inverse=True);ix=ix.ravel()
 weights=np.bincount(ix);n=len(weights)
 if n<2 or nboot<=0:return np.full((2,x.shape[1]),np.nan)
 s=np.zeros((n,x.shape[1]));np.add.at(s,ix,x)
 rng=np.random.default_rng(seed);res=np.empty((nboot,x.shape[1]))
 step=max(1,min(256,2000000//n))
 for i in range(0,nboot,step):
  draws=rng.integers(n,size=(min(nboot-i,step),n),dtype='i4')
  m=len(draws)
  counts=np.bincount((draws+n*np.arange(m)[:,None]).ravel(),minlength=m*n).reshape(m,n).astype('f8')
  res[i:i+step]=(counts@s)/(counts@weights)[:,None]
 return np.quantile(res,[.025,.975],axis=0)
def _doc_metrics(d,r,y):
 # Equal weight per eligible positive-bearing study. Within a study equal weight per query.
 q,t=d['q'],d['t'];p=d['report_pair'];doc=d['report_doc']
 # Collapse repeat endpoint measurements of the same pair within a study.
 _,idx=np.unique(np.column_stack((doc,p)),axis=0,return_index=True)
 v=p[idx];u=doc[idx]
 pairs=_groups(u,q[v]);m=_query_metrics(int(pairs.max())+1,pairs,y[v],r[v])
 _,f=np.unique(pairs,return_index=True)
 key=u[f]
 out={}
 for metric in ['map10','recall10','hit1']:
  valid=np.isfinite(m[metric])
  g,c=np.unique(key[valid],return_inverse=True);c=c.ravel()
  out[metric]=(g,np.bincount(c,weights=m[metric][valid])/np.bincount(c))
 return out

class Panel:
 def __init__(self,panel,axis,sidecar=None,scope='all'):
  self.path=Path(panel);self.sha=_sha(panel)
  self.d=d=_read(panel,'q','t','y','acc','conn','scaffold_group','report_pair','report_doc','report_endpoint','doc_id','focus','axis_sha256')
  self.axis=a=_read(axis,'acc','t','axis_sha256')
  self.n=n=len(d['conn']);self.T=T=len(a['acc'])
  if hashlib.sha256(('\n'.join(a['acc'])+'\n').encode()).hexdigest()!=str(a['axis_sha256']):raise ValueError('axis digest mismatch')
  if len(set(a['acc']))!=T:raise ValueError('duplicate scoring accession')
  assert len(a['t'])==T
  if str(a['axis_sha256'])!=str(d['axis_sha256']):
   # Accept only the proven extension to the exact 20,429-entry axis.
   if (str(d['axis_sha256']),str(a['axis_sha256']))!=('9dd2a0b9b201a9722ee9b812feef8969a4f0fc9f3d0f05daf38452d4691ec03f','aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'):
    raise ValueError('unrecognised axis change')
   if not T==20429:raise ValueError('expanded axis size mismatch')
  self.q=q=d['q'].astype('i8');self.t=t=d['t'].astype('i8');self.y=y=d['y'].astype('i1')
  assert np.array_equal(d['q'],q)and np.array_equal(d['t'],t)and np.array_equal(d['y'],y)
  if not (np.array_equal(np.unique(q),np.arange(n))and len(y)==len(q)==len(t) and t.min()>=0 and t.max()<T):raise ValueError('panel query/protein index mismatch')
  if not np.isin(y,(0,1)).all()or len(np.unique(q*T+t))!=len(q):raise ValueError('require one unambiguous measured sign per query and target')
  if not np.array_equal(d['acc'],a['acc'][t]):raise ValueError('panel accession does not map to the supplied scoring axis')
  assert (a['t'][t]<0).all()
  p=d['report_pair'];j=d['report_doc']
  assert len(p)==len(j)==len(d['report_endpoint'])and np.array_equal(np.unique(p),np.arange(len(q)))
  assert j.min()>=0 and j.max()<len(d['doc_id'])
  self.masks={'all':q>=0};self.source_sha=None;self.sidecar_sha=None;self.meta={}
  if self.path.stem.startswith('offaxis_c34'):self.masks['whitelisted_reference']=d['focus'].astype(bool)
  else:self.masks['conservative_focus']=d['focus'].astype(bool)
  if sidecar:
   u=_read(sidecar);self.sidecar_sha=_sha(sidecar)
   if str(u['axis_sha256'])!=str(a['axis_sha256']) or str(u['panel_sha256'])!=self.sha:raise ValueError('wrong sidecar digest')
   if 'source_sha'in u:self.source_sha=str(u['source_sha'])
   self.meta={k:int(u[k])for k in ('train_rows','train_ligands','train_proteins')if k in u}
   if not np.array_equal(u['t'],t):raise ValueError('incompatible stratum assignment')
   for k in ['linked','unlinked','missing_pfam','unlinked_annotated','family_component_unlinked','component_unlinked_annotated','distant','near08','strict_chemical','broad_clean','earlier','later']:
    if k in u:
     assert u[k].shape==q.shape
     self.masks[k]=u[k].astype(bool)
  self.summary=[];self.slices=[];self.curves=[];self.assays=[];self.caveats=[]
  self.methods={};self.vectors=defaultdict(dict)
 def overview(self,name,scope,sel,rank,raw,nominated,source,held=False):
  q=self.q[sel];t=self.t[sel];y=self.y[sel];r=rank[sel];nr=nominated[sel]
  m=_query_metrics(self.n,q,y,r);known=m['active']>0
  pos=y==1;hit=pos&(r>0)&(r<=10);weak=(y==0)&(r>0)&(r<=10)
  q0=np.unique(q)
  result=dict(method=name,scope=scope,stage=source,competitors=self.T if not held else len(np.unique(self.t)),
              n_queries=len(q0),positive_queries=int(known.sum()),n_pairs=len(y),active_pairs=int(pos.sum()),weak_pairs=int((~pos).sum()),
              active_targets=len(np.unique(t[pos])),recovered_targets=len(np.unique(t[hit])),
              active_returns=int(hit.sum()),weak_returns=int(weak.sum()),measured_recovery=_avg(hit[pos]),weak_return_rate=_avg(weak[~pos]),
              target_macro_recall=_weighted_mean(hit[pos],t[pos]),nomination_recall=_avg(nr[pos]>0),
              nominated_then_recovered=int((hit&(nr>0)).sum()),recovered_outside_nomination=int((hit&(nr==0)).sum()),
              unlabelled_slots=(10*self.n-int(hit.sum()+weak.sum())) if scope=='all'and not held else None)
  for k in ('map10','map10_all','hit1','recall10','any_hit'):result[k]=_avg(m[k][known])
  if raw is not None and not held:
   result['pair_auc']=_roc(y,raw[sel]);result['pair_average_precision']=_pr(y,raw[sel])
  if scope=='all':
   docs=_doc_metrics(self.d,rank,self.y)
   for k,(groups,v)in docs.items():
    result['doc_macro_'+k]=_avg(v)
    if not held:self.vectors['study_macro_'+k,'study'][name]=(groups,v)
   result['n_studies_with_active']=len(docs['map10'][0])
   if not held:
    for k in ('map10','recall10','hit1'):
     self.vectors[k,'scaffold'][name]=(self.d['scaffold_group'][known],m[k][known])
    for k in ('hits','weak'):
     self.vectors[k+'_per_query','scaffold'][name]=(self.d['scaffold_group'],m[k])
    self.vectors['active_pair_recall','protein'][name]=(t[pos],hit[pos].astype('f8'))
    self.vectors['weak_pair_return','protein'][name]=(t[~pos],weak[~pos].astype('f8'))
    for k,mask,returned in [('protein_macro_recall',pos,hit),('protein_macro_weak_return',~pos,weak)]:
     keys,codes=np.unique(t[mask],return_inverse=True);codes=codes.ravel()
     self.vectors[k,'protein'][name]=(keys,np.bincount(codes,weights=returned[mask])/np.bincount(codes))
    self.vectors['nomination_pair_recall','protein'][name]=(t[pos],(nr[pos]>0).astype('f8'))
   self.summary.append(result)
  else:self.slices.append(result)
 def inspect(self,name,pred,permutations=0,seed=20261225):
  if Path(pred).name.lower().startswith('smoke'):raise ValueError('unqualified smoke run')
  if name in self.methods:raise ValueError('duplicate method')
  q,t,y=self.q,self.t,self.y
  d=self.d;P=_read(pred)
  if 'top_scores' in P:
   z=P['top_scores']
   if z.shape!=P['top'].shape or not np.isfinite(z).all() or np.any(z[:,:-1]<z[:,1:]):raise ValueError('invalid nomination score order')
  if self.source_sha and 'source_sha'in P and str(P['source_sha'])!=self.source_sha:raise ValueError('wrong donor, ligand or pair fingerprint')
  if 'panel_sha256' in P and str(P['panel_sha256'])!=self.sha:raise ValueError('wrong panel digest')
  if 'axis_sha256' in P and str(P['axis_sha256'])!=str(self.axis['axis_sha256']):raise ValueError('wrong ranking universe')
  top=_top(P['top'],self.n,self.T);order=_top(P['order'],self.n,self.T)
  if order.shape[1]!=10:raise ValueError('final lists must have exactly ten slots')
  rank=_pair_rank(order,q,t)
  nominal=_pair_rank(top,q,t)
  raw=P.get('test_scores')
  if raw is not None:
   if raw.shape!=y.shape or not np.isfinite(raw).all():raise ValueError('test_scores must be finite and aligned to measured pairs')
   raw=raw.astype('f8')
  self.methods[name]=dict(prediction_hash=_sha(pred),check_train_and_test_digest=bool(self.source_sha and 'source_sha'in P),check_panel_digest=('panel_sha256'in P),check_axis_digest=('axis_sha256'in P),top_width=top.shape[1],n_rows=len(top),order_slots_outside_top=int((~(order[:,:,None]==top[:,None,:]).any(2)).sum()))
  for scope,sel in self.masks.items():
   if sel.any():self.overview(name,scope,sel,rank,raw,nominal,'final')
  main=next(x for x in self.summary if x['method']==name and x['stage']=='final')
  main.update(nomination_width=top.shape[1],order_slots_outside_top=self.methods[name]['order_slots_outside_top'],nominated_offaxis_fraction=float((self.axis['t'][top]<0).mean()),final_offaxis_fraction=float((self.axis['t'][order]<0).mean()),final_unique_offaxis=int(np.unique(order[self.axis['t'][order]<0]).size))
  if 'top_scores'in P:
   sc=P['top_scores'];main.update(tie_at_rank1_fraction=float((sc[:,0]==sc[:,1]).mean()),tie_at_nomination_tail=float((sc[:,-2]==sc[:,-1]).mean()))
   if sc.shape[1]>10:main['tie_at_rank10_fraction']=float((sc[:,9]==sc[:,10]).mean())
  if 'held'in P:
   held=_top(P['held'],self.n,self.T,pad=True)
   if (held>=0).sum(1).min()<min(len(np.unique(t)),held.shape[1]):raise ValueError('incomplete restricted protein ranking')
   if not np.isin(held[held>=0],np.unique(t)).all():
    raise ValueError('held ranking includes an unmeasured protein. Supply a list restricted to the measured rows or omit held.')
   rr=_pair_rank(held,q,t);self.overview(name,'all',q>=0,rr,None,rr,'observed_proteins_only',held=True)
  for mode,pr,limit in [('nomination',nominal,top.shape[1]),('final',rank,10)]:
   for k in sorted({1,3,5,10,20,25,32,48,50,64,72,100,128,200,256,limit}):
    if k>limit:continue
    returned=(pr>0)&(pr<=k);pos=y==1
    m=_query_metrics(self.n,q,y,pr,k)
    self.curves.append(dict(method=name,stage=mode,k=k,active_returns=int(m['hits'].sum()),weak_returns=int(m['weak'].sum()),recall=_avg(m['recall10'][m['active']>0]),micro_recall=_avg(returned[pos]),n_targets=len(np.unique(t[returned&pos])),n_queries_with_active=int((m['hits']>0).sum())))
  self.discriminate(name,rank,raw)
  self.concentration(name,rank)
  self.control(name,order,rank)
  self.detail(name,rank,nominal,raw)
  self.shuffled(name,order,rank,permutations,seed)
 def discriminate(self,name,rank,raw):
  q,t,y=self.q,self.t,self.y
  p=self.d['report_pair'];doc=self.d['report_doc'];ep=self.d['report_endpoint']
  m=np.arange(len(q))
  scopes=[('within_query',m,q),('within_protein',m,t),('within_study_protein_lane',p,_groups(doc,t[p],ep)),('within_study_query_lane',p,_groups(doc,q[p],ep))]
  for typ,score in [('returned',np.where(rank,11-rank,0)),('raw',raw)]:
   if score is None:continue
   for scope,idx,group in scopes:
    x,vals,used=_group_auc(y[idx],score[idx],group)
    self.assays.append(dict(method=name,score=typ,scope=scope,**x))
    if len(vals)>0:
     if 'study' in scope:
      # Each comparison group lies in a single study; bootstrap whole studies.
      first=np.unique(group,return_index=True)[1]
      cluster=doc[first[used]]
     elif scope=='within_query':cluster=self.d['scaffold_group'][used]
     else:cluster=used
     self.vectors[typ+'_'+scope,('study'if 'study'in scope else 'scaffold'if scope=='within_query'else 'protein')][name]=(cluster,vals)
 def concentration(self,name,rank):
  p=self.d['report_pair'];doc=self.d['report_doc'];y=self.y;q=self.q;t=self.t
  positive=y==1
  for typ,g,units in [('protein',t,np.arange(len(t))),('scaffold',self.d['scaffold_group'][q],np.arange(len(t))),('study',doc,p)]:
   v=positive[units]
   codes,cnt=np.unique(g[v],return_counts=True)
   if not len(codes):continue
   chosen=codes[cnt.argmax()]
   idx=np.unique(units[g!=chosen])
   if typ=='study':
    # Repeated observations present in other studies still qualify.
    assert np.array_equal(idx,np.unique(p[doc!=chosen]))
   x=_query_metrics(self.n,q[idx],y[idx],rank[idx]);ok=x['active']>0
   self.caveats.append(dict(method=name,omit_largest=typ,unit=int(chosen),active_units_before=int(v.sum()),active_units_omitted=int(cnt.max()),remaining_pos_queries=int(ok.sum()),remaining_pos_pairs=int(x['active'].sum()),map10=_avg(x['map10'][ok]),recall10=_avg(x['recall10'][ok]),active_count=int(x['hits'].sum()),weak_count=int(x['weak'].sum())))
 def control(self,name,order,rank):
  # Exact top-ten return expectation under any permutation of the original query lists.
  q,t,y=self.q,self.t,self.y;pos=y==1
  f=np.bincount(order.ravel(),minlength=self.T).astype('f8')/self.n
  row=next(x for x in self.summary if x['method']==name and x['stage']=='final')
  row['permutation_expected_actives']=float(f[t[pos]].sum())
  row['permutation_expected_weak']=float(f[t[~pos]].sum())
  row['permutation_excess_actives']=float(((rank>0)&pos).sum()-row['permutation_expected_actives'])
  row['permutation_excess_weak']=float(((rank>0)&~pos).sum()-row['permutation_expected_weak'])
  self.vectors['molecule_excess_recall','protein'][name]=(t[pos],(rank[pos]>0).astype(float)-f[t[pos]])

 def detail(self,name,rank,nom,score):
  y,q,t=self.y,self.q,self.t;pos=y==1
  p=self.d['report_pair'];doc=self.d['report_doc']
  g=_groups(doc,t[p],self.d['report_endpoint'])
  if not hasattr(self,'profile'):self.profile=[];self.stratnull=[];self.recalls={}
  self.recalls[name]=rank>0
  for k in np.unique(t):
   s=t==k;u=pos&s;v=~pos&s
   b=(rank>0).astype(float)
   self.profile.append(dict(method=name,protein=k,studies=len(np.unique(doc[s[p]])),nactive=int(u.sum()),nweak=int(v.sum()),active_top=int(b[u].sum()),weak_top=int(b[v].sum()),active_nominated=int((nom[u]>0).sum()),weak_nominated=int((nom[v]>0).sum()),active_recall=_avg(b[u]),weak_rate=_avg(b[v]),raw_auc=(_roc(y[s],score[s])if score is not None else None),present_auc=_roc(y[s],b[s])))
  for j in _partition(g):
   z=p[j]
   assert len(np.unique(q[z]))==len(z)
   a=pos[z];hit=rank[z]>0
   self.stratnull.append(dict(method=name,study=int(doc[j[0]]),protein=int(t[z[0]]),endpoint=self.d['report_endpoint'][j[0]],n=len(z),nactive=int(a.sum()),active_top=int(hit[a].sum()),weak_top=int(hit[~a].sum()),expected_active_top=float(hit.sum()*a.mean()),expected_weak_top=float(hit.sum()*(1.-a.mean())),mixed=int(a.any()and not a.all()),raw_auc=(_roc(a,score[z])if score is not None else None),present_auc=_roc(a,hit.astype(float))))
  mixed=[u for u in self.stratnull if u['method']==name and u['mixed']]
  row=next(x for x in self.summary if x['method']==name and x['stage']=='final')
  row['mixed_cells']=len(mixed)
  for m in ('active_top','weak_top','expected_active_top','expected_weak_top'):
   row['mixed_cells_'+m]=sum(x[m]for x in mixed)
  for typ,g,units in [('recovered_protein',t,np.arange(len(t))),('recovered_study',doc,p),('recovered_scaffold',self.d['scaffold_group'][q],np.arange(len(t)))]:
   v=pos[units]&(rank[units]>0)
   codes,cnt=np.unique(g[v],return_counts=True)
   if not len(codes):continue
   best=codes[cnt.argmax()]
   idx=np.unique(units[g!=best])
   m=_query_metrics(self.n,q[idx],y[idx],rank[idx]);ok=m['active']>0
   self.caveats.append(dict(method=name,omit_largest=typ,unit=int(best),active_units_before=int(v.sum()),active_units_omitted=int(cnt.max()),remaining_pos_queries=int(ok.sum()),remaining_pos_pairs=int(m['active'].sum()),map10=_avg(m['map10'][ok]),recall10=_avg(m['recall10'][ok]),active_count=int(m['hits'].sum()),weak_count=int(m['weak'].sum())))
 def shuffled(self,name,order,rank,reps,seed):
  if not hasattr(self,'permutations'):self.permutations=[]
  if reps<=0:return
  # Shuffle whole query lists, not receptor labels. All original scores and IDs remain intact.
  positive=self.y==1;w=~positive
  q,t=self.q,self.t;support=np.bincount(q[positive],minlength=self.n)
  denom=int((support>0).sum())
  scale=np.minimum(support,10).clip(1)
  rng=np.random.default_rng(seed);obs=np.zeros((reps+1,3))
  for i in range(reps+1):
   if i==0:r=rank
   else:
    random_id=rng.permutation(self.n)
    r=_pair_rank(order,random_id[q],t)
   z=(r>0)&positive
   ap=0.
   if z.any():
    qi=q[z];pos=r[z];p=np.lexsort((pos,qi));s=qi[p]
    prior=np.r_[True,np.diff(s)!=0];ind=np.arange(len(s))
    placed=1+ind-np.maximum.accumulate(ind*prior)
    ap=(placed/(pos[p]*scale[s])).sum()/denom
   obs[i]=[np.count_nonzero(z),np.count_nonzero(w&(r>0)),ap]
  expected=next(r for r in self.summary if r['method']==name and r['stage']=='final')
  assert abs(obs[0,2]-expected['map10'])<1.e-10
  for k,metric in enumerate(['active_returns','weak_returns','map10']):
   vals=obs[1:,k];base=obs[0,k];lo,hi=np.quantile(vals,[.025,.975])
   self.permutations.append(dict(method=name,metric=metric,value=base,draws=reps,seed=seed,permuted_mean=_avg(vals),null025=lo,null975=hi,p_greater_equal=(1+np.count_nonzero(vals>=base))/(reps+1),p_less_equal=(1+np.count_nonzero(vals<=base))/(reps+1)))
 def intervals(self,reference,nboot,seed):
  out=[];names=list(self.methods)
  assert reference in names
  ref=names.index(reference)
  for offset,((metric,axis),entries)in enumerate(self.vectors.items()):
   if reference not in entries:continue
   names=[m for m in self.methods if m in entries];ref=names.index(reference)
   group=entries[reference][0];n=len(group)
   if not n:continue
   if any(not np.array_equal(entries[m][0],group)for m in names):raise ValueError('Unpaired contrast')
   vals=np.column_stack([entries[name][1] for name in names]);avg=vals.mean(0)
   deltas=vals-vals[:,ref,None]
   low,high=_cluster_boot(np.column_stack([vals,deltas]),group,nboot,seed+offset)
   for j,m in enumerate(names):
    out.append(dict(method=m,reference=reference,metric=metric,clustering=axis,n=n,n_clusters=len(np.unique(group)),average=avg[j],low=low[j],high=high[j],delta=float(avg[j]-avg[ref]),delta_low=float(low[j+len(names)]),delta_high=float(high[j+len(names)]),replicates=nboot,seed=seed+offset))
  return out
 def contrasts(self,reference):
  from scipy.stats import binomtest
  rows=[]
  for n,x in self.recalls.items():
   if n==reference:continue
   base=self.recalls[reference]
   for k in np.unique(self.t):
    for y in [1,0]:
     sel=(self.t==k)&(self.y==y)
     if not np.any(sel):continue
     a=sel&x&~base;b=sel&~x&base
     gained=int(a.sum());lost=int(b.sum());disc=gained+lost
     test=float(binomtest(gained,disc).pvalue)if disc else 1.
     rows.append(dict(method=n,reference=reference,protein=int(k),label=y,n=int(sel.sum()),gained=gained,lost=lost,change=gained-lost,nominal_mcnemar=test))
  return rows
 def dump(self,out,reference,nboot,seed):
  out=Path(out);out.mkdir(parents=True,exist_ok=True)
  tables=dict(summary=self.summary,curves=self.curves,subgroups=self.slices,discrimination=self.assays,concentration=self.caveats,intervals=self.intervals(reference,nboot,seed),target_results=self.profile,target_contrasts=self.contrasts(reference),study_permutation=self.stratnull,permutations=self.permutations)
  for k,v in tables.items():_save(out/(k+'.tsv'),v)
  info=dict(protocol='independent-offaxis-v2',sidecar_sha256=self.sidecar_sha,source_sha=self.source_sha,**self.meta,panel_sha256=self.sha,axis_sha256=str(self.axis['axis_sha256']),n_proteins=self.T,n_queries=self.n,n_pairs=len(self.q),reference=reference,seed=seed,bootstrap=nboot,methods=self.methods,files={k+'.tsv':_sha(out/(k+'.tsv'))for k,v in tables.items()if len(v)})
  f=out/'manifest.json';tmp=f.with_suffix('.part'+str(os.getpid()));tmp.write_text(json.dumps(info,sort_keys=True,indent=2)+'\n',encoding='utf8');os.replace(tmp,f)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--panel',required=True);p.add_argument('--axis',required=True);p.add_argument('--sidecar')
 p.add_argument('--pred',action='append',required=True,help='NAME=PATH (repeatable)')
 p.add_argument('--reference');p.add_argument('--out',required=True)
 p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--seed',type=int,default=20261225);p.add_argument('--permutations',type=int,default=999)
 a=p.parse_args();panel=Panel(a.panel,a.axis,a.sidecar)
 for s in a.pred:
  k,path=s.split('=',1)
  if not k or Path(path).name.startswith('smoke')or k.startswith('smoke'):raise ValueError('empty name or unqualified smoke output')
  panel.inspect(k,path,a.permutations,a.seed)
  x=next(v for v in panel.summary if v['method']==k and v['stage']=='final')
  print(k,'primary MAP@10',round(x['map10'],7),'actives',x['active_returns'],'weak',x['weak_returns'],'targets recovered',x['recovered_targets'],flush=True)
 panel.dump(a.out,a.reference or next(iter(panel.methods)),a.bootstrap,a.seed)
if __name__=='__main__':main()
