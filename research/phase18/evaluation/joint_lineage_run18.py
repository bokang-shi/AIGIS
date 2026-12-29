"""Matched protein-family support and permutation controls in six library settings."""
from joint_panel_decide18 import *
import joint_lineage18 as policy
import hashlib
RUN='family_support'
BASES=('sure_dual_agree','early_dual','correct','broad','proof','low_confidence')
def enrolled(mode,local):
 a,l=roots(local)
 raw,g=history(local)
 src=l/'extension'/mode
 note=jsonread(src/'checks.json')
 receipt=src/'orders.json';doc=jsonread(receipt)
 assert sha(receipt)==note['orders']and doc['basis']==note['input']
 basis=doc['basis']
 assert basis['prior']==sha(l/'report'/mode/'checks.json')and basis['packet']==PACKET and basis['panel']==mode
 meta,base=ledger(local)
 assert meta['files']['independent']==sha(base/'independent.npz')
 b=read(base/'independent.npz')
 f=read(a/'registration.npz','direct_reps','prior_reps','cluster','first','novel')
 forward=mode.startswith('forward')
 if '_'in mode:
  fixture=load_direct(local);p,s,mapping=graph(fixture,mode)
  del fixture
 else:
  path=custody(['peers'],local)['peers']
  d=read(path);j=d['methods'].tolist().index(mode);p=d['ids'][:,j];s=d['scores'][:,j];mapping={}
 ids=np.arange(len(p),dtype='i4')
 if forward:ids=ids[f['novel']]
 assert stamp(ids)==doc['subjects']
 direct,tag=product(mode,l,'direct',ids,p,mapping)
 if local:
  assert mode=='mixed'
  path=a/'forecasts/mixed.npz'
  assert sha(path)==jsonread(path.with_suffix('.json'))['data']
  assert sha(path.with_suffix('.json'))==meta['screen']['predictions'][mode]
  result=read(path,*BASES[:2])
  expansion=rules.forecast(result[BASES[0]].astype('i4'),result[BASES[1]].astype('i4'),
          b['known'],direct,raw['original'][ids],raw['solo'][ids],p[ids],s[ids])
  result.update({k:expansion[k]for k in BASES[2:]})
  del expansion
 else:
  assert sha(src/'top.npz')==doc['data']
  result=read(src/'top.npz',*BASES,'index')
  np.testing.assert_array_equal(result.pop('index'),ids)
 for k in BASES:
  result[k]=result[k].astype('i2')
  assert stamp(result[k])==doc['orders'][k]
 reps=f['prior_reps']if forward else f['direct_reps']
 omit=None
 if mode=='disjoint':
  group=read(custody(['chemistry'],local)['chemistry'],'info')['info'][:,2]
  assert np.array_equal(group,group[reps][f['cluster']])
  omit=group[reps]
 if forward:
  assert (f['first'][reps]==2024).all()and(f['first'][ids]==2025).all()
  shadow=np.full(len(ids),-1,'i4')
 else:
  np.testing.assert_array_equal(f['cluster'][reps],np.arange(len(reps)))
  shadow=f['cluster'][ids]
 look=np.full(len(p),-1,'i4');look[reps]=np.arange(len(reps))
 peers=np.where(p[ids]>=0,look[p[ids]],-1)
 assert np.array_equal(peers<0,p[ids]<0)
 path=a.parents[1]/'registry/full/pfam.npz'if local else Path(os.environ['RUN'])/'inputs/registry/full/pfam.npz'
 info=dict(source=sha(receipt),direct=tag,graph=stamp(p),packet=PACKET,pfam=policy.PFAM,
       probabilities=stamp(s),subjects=stamp(ids),reference=stamp(reps),assignment=mapping,
       exclude=stamp(omit)if omit is not None else None,ballot=BIND)
 voter=(b['orient'][reps,0],b['orient'][reps,1],raw['original'][reps],raw['solo'][reps],b['known'],policy.bank(path))
 q=(result['correct'],result['broad'],result['early_dual'],raw['original'][ids],raw['solo'][ids],direct['joint_gate'],peers,s[ids],shadow)
 return voter,omit,ids,result,q,info
def predict(mode,local=False,take_rows=None):
 t=time.monotonic()
 voters,exclude,ids,orders,q,info=enrolled(mode,local)
 if take_rows is not None:
  ids=ids[take_rows]
  orders={k:h[take_rows]for k,h in orders.items()}
  q=tuple(x[take_rows]for x in q)
 mask=voters[4];stats={}
 print('registered',mode,len(ids),len(voters[0]),time.monotonic()-t,flush=True)
 for control in policy.CONTROL:
  state=policy.history(*voters,control=control,exclude=exclude)
  selected=policy.predict(state,*q)
  ix=np.r_[0,4,4,len(ids)-1,np.random.default_rng(92541).permutation(len(ids))[:21]]
  check=policy.predict(state,*(v[ix]for v in q),batch=3)
  for key,v in selected.items():
   np.testing.assert_array_equal(check[key],v[ix])
   parent='broad'if key in ('preserve','deep','two')else'correct'
   x=orders[parent];m=mask[x]
   name=control+'_'+key
   diff=int((m&(v!=x)).sum())
   if key not in ('bridge','promotion'):assert diff==0 and np.array_equal(m,mask[v])
   stats[name]=dict(parent=parent,displaced=diff,rows=int((v!=x).any(1).sum()),head=int((v[:,0]!=x[:,0]).sum()))
   orders[name]=v.astype('i2')
  del state
  print(control,round(time.monotonic()-t,1),flush=True)
 return ids,orders,stats,info
def scores(mode,ids,orders,local):
 meta,y=labels(local);tables=dict(metrics=[],effects=[],targets=[])
 for name,scopes in meta['roles'].items():
  for scope in scopes:
   if scope.startswith(('new_scaffold','strict_excluded'))!=mode.startswith('forward'):continue
   d=pack_panel(name,scope,meta,y,ids)
   count=dict(mode=mode,panel=name,scope=scope,**d.rows,studies=d.papers)
   a={k:accuracy(d,x)for k,x in orders.items()}
   comparisons=[]
   def link(h,j):
    if h!=j and (h,j)not in comparisons:comparisons.append((h,j))
   for k,z in a.items():
    tables['metrics'].append(dict(**count,method=k,**z.measures))
    if name=='offaxis'and scope in ('identity','new_scaffold','hard'):
     for t,n in zip(d.active_targets,d.totals,strict=True):
      valid=d.t==t
      tables['targets'].append(dict(mode=mode,scope=scope,method=k,protein=d.acc[t],active=n,
       weak=int((valid&(d.y==0)).sum()),A=int((valid&z.A).sum()),W=int((valid&z.W).sum()),
       top=int((valid&z.A&(z.rank==1)).sum()),map_credit=float(z.protein[t]/len(z.ap))))
   for k in policy.CASES:
    parent='broad'if k in ('preserve','deep','two')else'correct'
    label='family_'+k
    for ref in (parent,'exact_'+k,'shuffled_'+k,'correct','broad'):link(label,ref)
    link('exact_'+k,parent)
    if k not in ('bridge','promotion')and name=='supported_late':
     for key in policy.CONTROL:
      np.testing.assert_array_equal(a[key+'_'+k].rank,a[parent].rank)
   lo,hi,groups=intervals(d.group,[a[k].ap-a[r].ap for k,r in comparisons])
   for i,(k,r)in enumerate(comparisons):
    z,b=a[k],a[r];v,w=z.measures,b.measures
    g=z.protein-b.protein;leader=np.argmax(abs(g));remove=np.isin(d.valid,d.q[d.t==leader])
    change=z.ap-b.ap
    tables['effects'].append(dict(**count,method=k,reference=r,delta=float(change.mean()),lo=lo[i],hi=hi[i],groups=groups,
     study_delta=v['study']-w['study'],macro_delta=v['macro']-w['macro'],dA=v['A']-w['A'],dW=v['W']-w['W'],
     gain_A=int((z.A&~b.A).sum()),loss_A=int((b.A&~z.A).sum()),gain_W=int((z.W&~b.W).sum()),loss_W=int((b.W&~z.W).sum()),
     target_delta=v['targets']-w['targets'],leader=str(d.acc[leader])if abs(g).max()>0 else'',
     removed=int(remove.sum())if abs(g).max()>0 else 0,after=float(change[~remove].mean())if (~remove).any()else''))
   del a
 return tables
def summarize(tables):
 for label in ('identity','new_scaffold'):
  x={r['method']:r for r in tables['metrics']if r['scope']==label and r['panel']=='offaxis'}
  s={r['method']:r for r in tables['metrics']if r['scope']==label and r['panel']=='supported_late'}
  y={r['method']:r for r in tables['metrics']if r['scope']=='no_leader'}
  for k in x:
   if '_' in k and not (k.split('_')[-1]in ('rank','duet','visible','recent','most','backfill','level','fourth','preserve','keep','bridge')):continue
   u,v=x[k],s[k]
   print('%20s'%k,'%.5f %.5f'%(u['map10'],y.get(k,u)['map10']),u['A'],u['W'],u['targets'],'%.5f'%v['map10'],v['A'],v['W'])
def run(mode,local,quick):
 assert sha(SPEC)==SIG
 ids,orders,stats,info=predict(mode,local,np.s_[:640]if quick else None)
 if quick:print('probe',stats['family_tail']);return
 text={k:stamp(x)for k,x in orders.items()}
 if local:
  print('sealed',hashlib.sha256(json.dumps(text,sort_keys=True).encode()).hexdigest())
  g=scores(mode,ids,orders,local);summarize(g)
  targets=[r for r in g['targets']if r['scope']=='identity']
  for prot in sorted(set(k['protein']for k in targets if k['A']>0)):
   a={r['method']:r for r in targets if r['protein']==prot}
   print(prot,*['%s/%s %.4f'%(r['A'],r['W'],r['map_credit'])for r in [a[k]for k in ('correct','broad','family_rank','family_duet','family_visible','family_most','family_backfill')]])
  return
 out=directory()/RUN/mode;out.mkdir(parents=True,exist_ok=True)
 record=out/'orders.json';save=out/'top.npz'
 card=dict(mode=mode,rows=len(ids),lineage=info,changes=stats,code={k:sha(HERE/k)for k in
    (*FILES,'joint_lineage18.py','joint_lineage_run18.py','joint_panel_bank18.py','joint_panel_fit18.py','joint_panel_evidence18.py')},ranks=text)
 if record.exists():assert jsonread(record)==dict(**card,data=sha(save))
 else:
  write(save,index=ids,**orders)
  write(record,dict(**card,data=sha(save)))
 assert all(stamp(x)==jsonread(record)['ranks'][k]for k,x in orders.items())
 g=scores(mode,ids,orders,local)
 report={k:export(out/(k+'.tsv'),items)for k,items in g.items()}
 done=out/'checks.json'
 receipt=dict(job=os.environ['PBS_JOBID'],mode=mode,orders=sha(record),files=report,counts={k:len(v)for k,v in g.items()})
 if done.exists():
  old=jsonread(done);assert dict(old,job=receipt['job'])==receipt
 else:write(done,receipt)
 summarize(g)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,choices=range(1,len(CONDITIONS)+1),default=1)
 p.add_argument('--local',action='store_true');p.add_argument('--quick',action='store_true')
 opt=p.parse_args();run(CONDITIONS[opt.slot-1],opt.local,opt.quick)
