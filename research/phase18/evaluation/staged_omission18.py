"""Sensitivity after removing the largest target effect, with AP recomputed.

Protein positions occupied by the omitted target remain occupied and receive no
credit. Measured denominators and numbers of positive queries are recalculated.
These are diagnostics only. Never use the influential ID in prediction.
"""
from staged_joint18 import *
def credit(n,q,t,y,r):
 pos=y==1;den=np.bincount(q[pos],minlength=n)
 z=np.zeros((n,10),'i1')
 hit=(r>0)&pos;u=q[hit];i=r[hit]-1
 z[u,i]=1
 value=z.cumsum(1)[u,i]/((i+1)*den[u])
 return np.bincount(t[hit],weights=value,minlength=AXIS)/max(1,(den>0).sum())
def summarize(name,scope,method,ref,q,t,y,rank,prior,clusters,boot=2400):
 n=len(clusters)
 assert np.isin(y,[0,1]).all()and np.array_equal(np.shape(q),np.shape(y))
 before=credit(n,q,t,y,prior);after=credit(n,q,t,y,rank)
 effect=after-before
 gain=np.bincount(t[(rank>0)&(y==1)],minlength=AXIS)-np.bincount(t[(prior>0)&(y==1)],minlength=AXIS)
 variants={'all':-1}
 if np.any(abs(effect)>1e-14):variants['max_abs_ap']=int(abs(effect).argmax())
 if np.any(effect>1e-14):variants['max_ap_gain']=int(effect.argmax())
 if np.any(gain>0):variants['max_active_gain']=int(gain.argmax())
 if np.any(before>0):variants['largest_baseline']=int(before.argmax())
 out=[];cache={}
 for why,rem in variants.items():
  if rem not in cache:
   pick=t!=rem
   a=sc._query_metrics(n,q[pick],y[pick],rank[pick])
   b=sc._query_metrics(n,q[pick],y[pick],prior[pick])
   valid=a['active']>0
   delta=(a['map10_all']-b['map10_all'])[valid]
   if rem==-1 and len(delta):assert abs(delta.mean()-effect.sum())<1e-11
   low,high=(sc._cluster_boot(delta[:,None],clusters[valid],boot,76855)[:,0]if len(delta)else(np.nan,np.nan))
   cache[rem]=dict(positive_queries=int(valid.sum()),A=int(y[pick].sum()),W=int((y[pick]==0).sum()),
     base_A=int(b['hits'].sum()),dA=int(a['hits'].sum()-b['hits'].sum()),base_W=int(b['weak'].sum()),
     dW=int(a['weak'].sum()-b['weak'].sum()),base_map=sc._avg(b['map10_all'][valid]),map=sc._avg(a['map10_all'][valid]),
     delta=sc._avg(delta),lo=low,hi=high,blocks=len(np.unique(clusters[valid])),reps=boot,
     coverage_base=len(np.unique(t[pick&(y==1)&(prior>0)])),coverage=len(np.unique(t[pick&(y==1)&(rank>0)])))
  out.append(dict(panel=name,scope=scope,method=method,comparator=ref,screen=why,omitted=rem,
   excluded_credit=float(effect[rem])if rem>=0 else 0.,excluded_active=int(gain[rem])if rem>=0 else 0,**cache[rem]))
 return out
def joint(root,name,boot):
 if name not in ALLOWED:raise ValueError(name)
 pred=root/'frozen'/name;reports=root/'reports'/name
 d,digest=prepare(root,name)
 issued=json.loads((reports/'manifest.json').read_text('utf8'))
 check=issued['checks']
 assert check['axis']==ORDER and check['inputs_sha']==digest and check['panel']==name
 assert check['ready_sha']==sc._sha(pred/'ready.json')
 for k,sha in issued['outputs'].items():assert sc._sha(reports/k)==sha
 ready=json.loads((pred/'ready.json').read_text('utf8'))
 for design in DESIGNS:
  f=pred/(design+'.json')
  assert sc._sha(f)==ready['commits'][design]
  assert sc._sha(f.with_suffix('.npz'))==json.loads(f.read_text('utf8'))['sha']
 labels=root/'labels'/(name+'.npz')
 assert sc._sha(labels)==check['labels_sha']
 info=sc._read(labels)
 assert digest==str(info['inputs_sha'])and np.array_equal(info['query_origin'],d['query_origin'])
 q,t,y=info['q'],info['t'],info['y']
 strata={'all':np.ones(len(q),bool)}
 for k in ('held_only','same_study_positive','both_banks_unseen','cross_component_unseen','absent_and_novel','exclude_grant','novel_focus'):
  if 'scope_'+k in info:strata[k]=info['scope_'+k]
 rows=[]
 for design in ('full','scaffold_96'):
  z=sc._read(pred/(design+'.npz'))
  for method in ('union_chosen','chosen'):
   prior=sc._pair_rank(d[method][:,:10],q,t)
   for arm in ('expanded','anchored'):
    rank=sc._pair_rank(z[method+'__'+arm],q,t)
    for key,mask in strata.items():
     if design!='full'and key not in ('all','both_banks_unseen','absent_and_novel'):continue
     if method=='chosen'and arm!='expanded':continue
     rows+=summarize(name,key,method+'__'+design+'__'+arm,method,q[mask],t[mask],y[mask],
        rank[mask],prior[mask],info['components'],boot)
 path=reports/'omissions.tsv';sc._save(path,rows)
 graph.jsonout(reports/'omissions.json',dict(source=sc._sha(reports/'manifest.json'),file=sc._sha(path),
  script=sc._sha(Path(__file__)),job=os.getenv('PBS_JOBID','local'),panel=name,bootstrap=boot))
 emit(name,len(rows),'paired target omission checks')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--panel',choices=ALLOWED,required=True)
 ap.add_argument('--bootstrap',type=int,default=2400);opt=ap.parse_args();joint(opt.root,opt.panel,opt.bootstrap)
