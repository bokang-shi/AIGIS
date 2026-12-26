"""Score only signed development outputs. Sealed labels and nominations are distinct inputs."""
from series_capture_place18 import *
import joint_panel_audit18 as audit
import series_paced_post18 as post
from collections import defaultdict
import copy,csv
from types import SimpleNamespace
ELIG='b02da121bb4d04d19835bdc515ecb563ce0612a4f0e73bd40e51a4ba00290753'
EXTRA=('paper_and_key','transitive_all_keys')
def load_guard(local):
 data=read(pin(roster(local)/'eligibility.npz',ELIG))
 x,y=packets(local)
 before=read(x,'origin','arm','known')
 for k in ('origin','arm'):np.testing.assert_array_equal(data[k],before[k])
 later=read(y,'index','strict')
 np.testing.assert_array_equal(np.flatnonzero(data['primary']),later['index'][later['strict']])
 for k in EXTRA:assert not (data[k]&~data['primary']).any()
 return data,~before['known']
def subset(mode,name,level,meta,z,ix,guard):
 if level not in EXTRA:return audit.pack_panel(name,level,meta,z,ix)
 assert base(mode)=='forward'
 m=copy.deepcopy(meta);a=z.copy()
 prefix=name+'_'
 q=z[prefix+'q'];t=z[prefix+'t'];y=z[prefix+'y']
 prior=z[prefix+'scope_new_scaffold'];keep=prior&guard[level][q]
 assert np.array_equal(keep,guard[level][q])
 a[prefix+'scope_'+level]=keep
 a[prefix+'component_'+level]=z[prefix+'component_new_scaffold']
 pos=keep&(y==1)
 m['roles'][name][level]=dict(active=int(pos.sum()),proteins=len(np.unique(t[pos])),positive=len(np.unique(q[pos])),
   queries=len(np.unique(q[keep])),pairs=int(keep.sum()))
 return audit.pack_panel(name,level,m,a,ix)
def archive_records(mode):
 approved,offers=registered(mode)
 notes,final=call(mode)
 orders=read(final);rows=orders.pop('rows')
 molecular=registered(base(mode))[1]
 budgets=depths(mode)
 with np.load(offers)as f:
  np.testing.assert_array_equal(rows,f['rows'])
  values={k:f[k]for k in budgets}
 if 'molecule'not in values:
  values['molecule']=read(molecular,'molecule')['molecule'][:,:24].copy()
 anchors,inputs=foundation(mode)
 np.testing.assert_array_equal(rows,inputs[3])
 source={}
 for k,head in anchors.items():
  m=notes['methods'][k]
  branch={v:orders[k+'__'+v]for v in m}
  np.testing.assert_array_equal(head,branch['base'])
  for method,val in branch.items():
   assert stamp(val)==m[method]['digest']
   mask=inputs[0][head];frozen=~mask|(mask.cumsum(1)<=2)
   assert np.array_equal(mask,inputs[0][val])and np.array_equal(val[frozen],head[frozen])
   assert int((head!=val).sum())==m[method]['changed']
  source[k]=branch
 return SimpleNamespace(rows=rows,offers=values,orders=source)
def queries(mask,d):return len(np.unique(d.q[mask]))
def basic(d):
 return dict(scope=d.scope,**d.rows,weak=int((d.y==0).sum()),papers=d.papers)
def groups_for(d,z):
 # Native anonymised document codes, including weak-only queries and
 # weak-only papers. Publication aliases are not independent replicates.
 tag=d.name+'_'
 keep=z[tag+'scope_'+d.scope]
 back=np.full(len(keep),-1,'i4');back[keep]=np.arange(keep.sum())
 pair=back[z[tag+'event']]
 paper=z[tag+'paper'];valid=pair>=0
 assert np.array_equal(pair[valid],d.report['pair'])
 return {int(k):pair[(paper==k)&valid]for k in np.unique(paper[valid])}
def new_counts(d,hit,baseA,baseW):
 a=hit&(d.y==1);w=hit&(d.y==0)
 targets=np.unique(d.t[a]);known=np.unique(d.t[baseA])
 return dict(A=int(a.sum()),W=int(w.sum()),AQ=queries(a,d),WQ=queries(w,d),T=len(targets),
  extra_A=int((a&~baseA).sum()),extra_W=int((w&~baseW).sum()),new_T=len(np.setdiff1d(targets,known)),lost_T=len(np.setdiff1d(known,targets)))
def ceiling(d,mask,base,risk,record):
 role=risk[base[d.eligible]]
 old=(record.A)
 gain=(d.y==1)&mask&~old
 target=np.bincount(d.q[gain],minlength=len(role))
 denominator=np.bincount(d.q[d.y==1],minlength=len(role))[d.valid]
 free=role&(role.cumsum(1)>2)
 loc=record.rank[old]-1
 guarded=np.zeros_like(free);guarded[d.q[old],loc]=True
 width=(free&~guarded).sum(1)
 # Ensure any increase leaves true returns present and the first two
 # unfamiliar ranks intact. Extra slots can be awarded only on that query.
 result={}
 for count in (1,2,10):
  possible=np.minimum(target,np.minimum(count,width))
  result[f'safe_gain_{count}']=int(possible.sum())
  result[f'safe_queries_{count}']=int((possible>0).sum())
 good=free&~guarded
 priority=good&(good.cumsum(1)<=target[:,None])
 final=guarded|priority
 ap=(final*final.cumsum(1)/np.arange(1,11)).sum(1)[d.valid]/denominator
 result['safe_AP']=float(ap.mean())
 assert result['safe_AP']+1.e-12>=record.measures['map10']
 return result
def protocol(d,mode,key,anchor,scores,tables,risk):
 assert risk[d.t].all()
 head=audit.accuracy(d,anchor)
 baseA,baseW=head.A,head.W
 test=mode==base(mode)and d.scope in ('identity','new_scaffold')
 reports=d.native if test else{}
 events={};orders={}
 for method,x in scores.items():
  raw=x[d.ix]==d.t[:,None]
  for budget in (10,24,184):
   if budget>x.shape[1]:continue
   events[method,budget]=raw[:,:budget].any(1)
   if budget==10:orders['offer_'+method]=audit.accuracy(d,x[:,:10])
 for budget in (24,184):
  masks=[v for (k,b),v in events.items()if b==budget]
  if masks:events['union',budget]=np.logical_or.reduce(masks)
 initial=dict(mode=mode,anchor=key,**basic(d))
 for (method,budget),mask in events.items():
  summary=dict(**initial,method=method,depth=budget)
  tables['nomination'].append(dict(**summary,**new_counts(d,mask,baseA,baseW),**ceiling(d,mask,anchor,risk,head)))
  if test and key=='broad_spare':
   for t in d.active_targets:
    target=d.t==t
    a=target&(d.y==1);w=target&(d.y==0)
    tables['nomination_targets'].append(dict(mode=mode,scope=d.scope,method=method,depth=budget,protein=d.acc[t],
      active=int(a.sum()),weak=int(w.sum()),A=int((a&mask).sum()),W=int((w&mask).sum()),
      base_A=int((a&baseA).sum()),base_W=int((w&baseW).sum()),gain=int((a&mask&~baseA).sum())))
   if budget>10:
    for j,ix in reports.items():
     valid=d.y[ix]==1;added=mask[ix]&valid&~baseA[ix]
     tables['papers'].append(dict(mode=mode,scope=d.scope,method=method,depth=budget,paper=j,
       active=int(valid.sum()),weak=int((~valid).sum()),proteins=len(np.unique(d.t[ix][valid])),
       A=int((valid&mask[ix]).sum()),W=int((~valid&mask[ix]).sum()),base_A=int(baseA[ix].sum()),
       gain=int(added.sum()),new_targets=len(np.setdiff1d(d.t[ix][added],d.t[baseA]))))
 if key=='broad_spare':
  tests=[(k,'offer_molecule')for k in orders if k!='offer_molecule']
  tests.extend([('offer_family','offer_shuffle'),('offer_paired','offer_leader'),('offer_signed','offer_paired')])
  tables['opportunity'].extend(post.paired(d,orders,tests,initial))
def admissions(d,mode,key,policies,results,stored):
 h=dict(mode=mode,anchor=key,**basic(d));src={k:audit.accuracy(d,x)for k,x in policies.items()}
 prior=src['base']
 for name,m in src.items():
  assert np.array_equal(m.rank==1,prior.rank==1)
  tables=dict(**h,policy=name,**m.measures,
    extra_A=int((m.A&~prior.A).sum()),extra_W=int((m.W&~prior.W).sum()),
    lost_A=int((~m.A&prior.A).sum()),lost_W=int((~m.W&prior.W).sum()),
    new_targets=len(np.setdiff1d(d.t[m.A],d.t[prior.A])),lost_targets=len(np.setdiff1d(d.t[prior.A],d.t[m.A])))
  results['returns'].append(tables)
  if mode==base(mode)and d.scope in ('identity','new_scaffold'):
   for t in d.active_targets:
    i=d.t==t
    results['receptors'].append(dict(mode=mode,scope=d.scope,anchor=key,policy=name,protein=d.acc[t],
     active=int((i&(d.y==1)).sum()),weak=int((i&(d.y==0)).sum()),A=int((m.A&i).sum()),W=int((m.W&i).sum()),
     extra_A=int((m.A&i&~prior.A).sum()),lost_A=int((~m.A&i&prior.A).sum()),
     extra_W=int((m.W&i&~prior.W).sum()),lost_W=int((~m.W&i&prior.W).sum())))
 tests=[(k,'base')for k in src if k!='base']
 tests.extend(('family_'+tag,'shuffle_'+tag)for tag in ('tail','shield','priority','corroborated'))
 tests.extend(('paired_'+tag,'molecule_'+tag)for tag in ('tail','shield','priority'))
 results['effects'].extend(post.paired(d,src,tests,h))
 k=(base(mode),d.scope,key)
 if mode==base(mode):stored[k]=src
 else:
  old=stored[k]
  np.testing.assert_array_equal(old['base'].rank,prior.rank)
  merged=old|{'control_'+n:v for n,v in src.items()}
  tests=[(n,'control_'+n)for n in src if n!='base']
  results['controls'].extend(post.paired(d,merged,tests,h))
def evaluate(reader,meta,z,guard,risk):
 tables=defaultdict(list);cache={}
 for mode in MODES:
  data=reader(mode)
  for scope in (*post.eligible(mode),*(EXTRA if base(mode)=='forward'else())):
   d=subset(mode,'supported_late',scope,meta,z,data.rows,guard)
   assert not risk[d.t].any()
   for key,values in data.orders.items():
    summary=audit.accuracy(d,values['base'])
    for k,v in values.items():
     current=audit.accuracy(d,v)
     np.testing.assert_array_equal(current.rank,summary.rank)
    tables['invariance'].append(dict(mode=mode,anchor=key,**basic(d),verified=len(values),**summary.measures))
  for scope in (*post.examples(mode),*(EXTRA if base(mode)=='forward'else())):
   d=subset(mode,'offaxis',scope,meta,z,data.rows,guard)
   assert risk[d.t].all()
   if scope in ('identity','new_scaffold'):d.native=groups_for(d,z)
   for key,values in data.orders.items():
    protocol(d,mode,key,values['base'],data.offers,tables,risk)
    admissions(d,mode,key,values,tables,cache)
  del data;gc.collect()
  print('audited',mode,len(tables['returns']),flush=True)
 return tables
def run_score():
 t=time.monotonic()
 signatures={}
 for mode in MODES:
  merged0,_=registered(mode);placed0,_=call(mode)
  assert placed0['rows']==merged0['rows']
  signatures[mode]=dict(decisions=sha(target(mode)/'receipt.json'),proposals=sha(directory(mode)/'receipt.json'))
 cfg=dict(orders=signatures,packet=audit.PACKET,guard=ELIG,code={k:sha(HERE/k)for k in
  ('series_capture_assess18.py','joint_panel_audit18.py','series_paced_post18.py','series_capture_place18.py')})
 d=root()/'assessment';d.mkdir(exist_ok=True,parents=True)
 log=d/'report.json'
 if log.exists():
  h=load(log);assert h['source']==cfg
  for k,digest in h['files'].items():pin(d/(k+'.tsv'),digest)
  print('verified',sha(log));return
 metadata,labels=audit.labels(False);guard,risk=load_guard(False)
 tables=evaluate(archive_records,metadata,labels,guard,risk)
 filenames={k:audit.export(d/(k+'.tsv'),rows)for k,rows in tables.items()}
 text(log,dict(source=cfg,files=filenames,counts={k:len(v)for k,v in tables.items()},seconds=time.monotonic()-t,job=os.environ['PBS_JOBID']))
 print('done',sha(log))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Checks required')
 run_score()

