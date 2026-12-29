"""Unlabelled series rankings followed by a separate matched development evaluation."""
from joint_lineage_run18 import *
import joint_context18 as fields
import joint_context_vote18 as roles
HERE0='series_context'
ANCHORS=('correct','broad','exact_rank','exact_visible','exact_preserve')
NOMINATED=('inside','agreement','spare','broad_spare','leader','reward','retain','targeted')
def packet(mode,*,local=False):
 voters,exclude,ids,old,q,info=enrolled(mode,local)
 known=voters[4]
 p,s,self_id=q[-3:]
 path=roots(local)[1]/RUN/mode
 receipt=jsonread(path/'checks.json');r=jsonread(path/'orders.json')
 assert sha(path/'orders.json')==receipt['orders']and r['lineage']==info
 if local:
  # Regenerate the unavailable cluster snapshot from the audited local bank.
  # Every candidate order must match the cluster hashes before evaluation.
  assert mode=='mixed'
  state=policy.history(*voters,control='exact',exclude=exclude)
  exact=policy.predict(state,*q)
  anchors={k:(old[k]if k in old else exact[k[6:]]).astype('i2')for k in ANCHORS}
  del state,exact
 else:
  assert sha(path/'top.npz')==r['data']
  anchors=read(path/'top.npz',*ANCHORS,'index')
  np.testing.assert_array_equal(ids,anchors.pop('index'))
 for k,x in anchors.items():assert r['ranks'][k]==stamp(x)
 anchors['first']=q[3]
 files=custody(['registration',*('horizon_'+k for k in DEV)],local)
 a=read(files['registration'],'origin','sources','prior_reps','direct_reps')
 reps=a['prior_reps'if mode.startswith('forward')else'direct_reps']
 assert stamp(reps)==info['reference']
 raw=np.empty((len(a['origin']),6,184),'i2')
 headers={}
 for k,arm in enumerate(DEV):
  take=a['sources']==k;origin=a['origin'][take]
  f=files['horizon_'+arm]
  with np.load(f)as data:
   np.testing.assert_array_equal(data['origin'][origin],origin)
   for z,key in enumerate(fields.CHANNEL):
    v=data[key][origin]
    assert np.issubdtype(v.dtype,np.integer)and v.min()>=0 and v.max()<20429
    raw[take,z]=v
  headers[arm]=sha(f)
 matrix=fields.reduce_bank(raw,known);del raw
 state=fields.reference(matrix[reps],exclude=exclude)
 query=matrix[ids];del matrix
 source=dict(mode=mode,prior=sha(path/'orders.json'),views=headers,roster=stamp(ids),registration=sha(files['registration']),
             files={k:sha(HERE/k)for k in ('joint_context18.py','joint_context_vote18.py',
                      'joint_context_run18.py','joint_lineage_run18.py','first_ballot18.py')},components=int(query.nnz))
 return ids,anchors,known,query,state,p,s,self_id,source
def forecasts(mode,*,local=False,smoke=False):
 ix,anchors,role,query,state,p,s,ignore,source=packet(mode,local=local)
 if smoke:
  take=np.r_[0:128,len(ix)-128:len(ix)]
  anchors={k:v[take]for k,v in anchors.items()}
  ix,query,p,s,ignore=(v[take]for v in (ix,query,p,s,ignore))
 positive=((p>=0)&(s>.33)).any(1)
 print('prepare',mode,query.shape,state['bank'].shape,flush=True)
 r,c=fields.predict(query,state,p,s,ignore,batch=56)
 outputs=roles.place(role,anchors,r,c,positive)
 test=np.r_[19,4,len(ix)-1,4,np.random.default_rng(149302).permutation(len(ix))[:27]]
 other,g=fields.predict(query[test],state,p[test],s[test],ignore[test],batch=9)
 for k,v in r.items():
  np.testing.assert_array_equal(other[k],v[test])
  np.testing.assert_allclose(g[k],c[k][test],rtol=0.,atol=.00005)
 trial=roles.place(role,{k:v[test]for k,v in anchors.items()},other,g,positive[test])
 for k,v in outputs.items():np.testing.assert_array_equal(trial[k],v[test])
 results={**{k:anchors[k]for k in ANCHORS},**outputs}
 nominations={'offer_'+k:v for k,v in r.items()}
 nominations['offer_original']=anchors['first']
 files={k:v.astype('i2')for k,v in {**results,**nominations}.items()}
 info={}
 for k,v in outputs.items():
  ref=anchors[roles.parent(k)];supported=role[ref]
  assert np.array_equal(v[supported],ref[supported])
  info[k]=dict(parent=roles.parent(k),edits=int((v!=ref).any(1).sum()),direct=int(supported.sum()))
 return ix,files,dict(source=source,proposals=list(nominations),decisions=list(results),verified=info,
            entrants={k:stamp(v)for k,v in files.items()})
def evaluate(mode,index,predictions):
 meta,y=labels(False);tables={k:[]for k in ('summary','effects','targets')}
 comparisons=[]
 def add(k,h):
  if (k,h)not in comparisons:comparisons.append((k,h))
 for k in NOMINATED:
  add(k,roles.parent(k));add(k,'broad'if k=='broad_spare'else'correct')
 for k in fields.SCORES:
  add('offer_'+k,'offer_original')
 for name,scopes in meta['roles'].items():
  for scope in scopes:
   if scope.startswith(('new_scaffold','strict_excluded'))!=mode.startswith('forward'):continue
   d=pack_panel(name,scope,meta,y,index)
   base=dict(mode=mode,panel=name,scope=scope,**d.rows,papers=d.papers)
   z={}
   for k,v in predictions.items():
    restricted=k.startswith('offer_')
    if name!='offaxis'and restricted:continue
    scoring=v[:,:10]
    value=accuracy(d,scoring)
    z[k]=value
    coverage=(v[d.ix]==d.t[:,None]).any(1)
    a=coverage&(d.y==1);w=coverage&(d.y==0)
    tables['summary'].append(dict(**base,method=k,full=int(not restricted),**value.measures,
        depth=v.shape[1],active_depth=int(a.sum()),weak_depth=int(w.sum()),breadth_depth=len(np.unique(d.t[a]))))
    if name=='offaxis'and scope in ('identity','new_scaffold'):
     for t,n in zip(d.active_targets,d.totals,strict=True):
      hit=d.t==t
      tables['targets'].append(dict(mode=mode,scope=scope,method=k,protein=str(d.acc[t]),active=n,
       weak=int((hit&(d.y==0)).sum()),A=int((hit&value.A).sum()),W=int((hit&value.W).sum()),
       first=int((hit&value.A&(value.rank==1)).sum()),lead_weak=int((hit&value.W&(value.rank==1)).sum()),
       broad_A=int((hit&a).sum()),broad_W=int((hit&w).sum()),map_credit=float(value.protein[t]/len(value.ap))))
   if name=='supported_late':
    for k in roles.CASCADE:np.testing.assert_array_equal(z[k].rank,z[roles.parent(k)].rank)
   tests=[(k,h)for k,h in comparisons if k in z and h in z]
   lo,hi,groups=intervals(d.group,[z[k].ap-z[h].ap for k,h in tests])
   for j,(k,h)in enumerate(tests):
    v=z[k];b=z[h];e=v.ap-b.ap
    impact=v.protein-b.protein;leader=np.argmax(abs(impact))
    other=~np.isin(d.valid,d.q[d.t==leader])
    diff=lambda key:v.measures[key]-b.measures[key]
    tables['effects'].append(dict(**base,method=k,reference=h,delta=float(e.mean()),lo=lo[j],hi=hi[j],groups=groups,
       study_delta=diff('study'),macro_delta=diff('macro'),dA=diff('A'),dW=diff('W'),dA1=diff('A1'),dW1=diff('W1'),
       gain_A=int((v.A&~b.A).sum()),loss_A=int((b.A&~v.A).sum()),gain_W=int((v.W&~b.W).sum()),loss_W=int((b.W&~v.W).sum()),
       target_delta=diff('targets'),influence=str(d.acc[leader])if abs(impact).max()>0 else'',
       after=float(e[other].mean())if other.any()else''))
 return tables
def campaign(mode):
 folder=directory()/HERE0/mode;folder.mkdir(parents=True,exist_ok=True)
 save=folder/'ranks.npz';log=folder/'orders.json';done=folder/'checks.json'
 t=time.time()
 if log.exists():
  record=jsonread(log)
  assert record['source']['mode']==mode and record['data']==sha(save)
  for k,h in record['source']['files'].items():assert sha(HERE/k)==h
  predictions=read(save);ids=predictions.pop('index')
 else:
  ids,predictions,record=forecasts(mode)
  write(save,index=ids,**predictions)
  record=dict(**record,data=sha(save));write(log,record)
 assert stamp(ids)==record['source']['roster']
 assert all(stamp(y)==record['entrants'][k]for k,y in predictions.items())
 print('sealed',mode,time.time()-t,sha(log),flush=True)
 data=evaluate(mode,ids,predictions)
 out={k:export(folder/(k+'.tsv'),v)for k,v in data.items()}
 memo=dict(job=os.environ['PBS_JOBID'],mode=mode,orders=sha(log),outputs=out,counts={k:len(v)for k,v in data.items()})
 if done.exists():
  prior=jsonread(done)
  assert dict(prior,job=memo['job'])==memo
 else:write(done,memo)
 print('complete',mode,time.time()-t,sha(done),flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,choices=range(1,len(CONDITIONS)+1),required=True)
 p.add_argument('--smoke',action='store_true');p.add_argument('--local',action='store_true')
 options=p.parse_args()
 if options.local and not options.smoke:p.error('Use --smoke for a local packet check')
 mode=CONDITIONS[options.slot-1]
 if options.smoke:
  ix,pred,record=forecasts(mode,local=options.local,smoke=True)
  print('Validated signed reference and sample',len(ix),len(pred),record['source']['prior'])
 else:campaign(mode)
