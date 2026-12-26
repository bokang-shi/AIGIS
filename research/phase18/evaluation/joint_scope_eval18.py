"""Validate all eight prediction blocks before loading the approved development scoring packet."""
from joint_scope_inputs18 import *
from joint_scope_rank18 import equal,locked,scopes
import series_capture_assess18 as before
import joint_panel_audit18 as audit
import series_paced_post18 as post
from collections import defaultdict
CODE=('joint_scope_rank18.py','joint_scope_eval18.py','joint_panel_audit18.py','series_capture_assess18.py','series_paced_post18.py','joint_panel_evidence18.py')
def identity():
 return dict(axis=AXIS,book=sha(BOOK),code={k:sha(HERE/k)for k in CODE},packet=audit.PACKET,guard=before.ELIG)
def validate(book):
 blocks=defaultdict(list);info=identity();files={}
 for slot in range(1,SLOTS+1):
  f=log(slot);r=load(f);mode,lo,hi=span(slot)
  assert r['source']==dict(slot=slot,mode=mode,lo=lo,hi=hi,axis=AXIS,book=sha(BOOK),code=info['code']['joint_scope_rank18.py'])
  data=read(pin(f.with_suffix('.npz'),r['file']))
  assert r['arrays']=={k:digest(v)for k,v in data.items()}
  assert all(len(v)==hi-lo for v in data.values())
  assert set(data)=={'index','origin','arm'}|{s+'_count'for s in scopes(mode)}|{
    s+'_'+a+'_'+stage for s in scopes(mode)for a in ANCHORS for stage in ('base','final')}
  blocks[mode].append(data);files[f.name]=sha(f)
 agg={};info['blocks']=files;info['orders']={}
 expected=read(locate(book,'queries/rarity/orders.npz'))
 known=expected['known']
 for mode in MODES:
  values=blocks[mode]
  v={k:np.concatenate([a[k]for a in values])for k in values[0]}
  rows=v['index'];forward=mode=='forward'
  truth=read(locate(book,'queries/rarity/forward.npz'))if forward else expected
  baseline=read(locate(book,'results/series_context/'+mode+'/ranks.npz'),'index',*ANCHORS)
  equal(rows,truth['index']if forward else np.arange(47751));equal(rows,baseline['index'])
  for k in ('arm','origin'):equal(v[k],expected[k][rows])
  p,w=(read(locate(book,'queries/rarity/peers.npz'),mode+'_'+field)[mode+'_'+field]for field in ('peers','weights'))
  votes=((p>=0)&(w>.33)).sum(1)
  equal(v['voters_count'],votes)
  equal(v['whole_count'],np.where(votes>0,21066 if forward else 42799,0))
  if not forward:assert np.all((v['component_count']>=votes)&(v['component_count']<=v['whole_count']))
  for a in ANCHORS:
   parent=v['whole_'+a+'_base'];equal(parent,baseline[a])
   equal(v['whole_'+a+'_final'],truth[a+'__peers_deadline'])
   for s in scopes(mode):
    key=s+'_'+a
    base,final=v[key+'_base'],v[key+'_final']
    for arr in (base,final):
     locked(parent,arr,known);equal(arr[votes==0],parent[votes==0])
    equal(np.sort(base,axis=1),np.sort(final,axis=1))
  info['orders'][mode]={k:digest(x)for k,x in v.items()}
  agg[mode]=v
 return agg,known,info
def perturb(v,mode,known,tables):
 votes=v['voters_count'];n=len(votes)
 bands={'all':np.ones(n,bool),'no_trust':votes==0,'one':votes==1,'two_to_four':(votes>=2)&(votes<=4),
   'five_to_twelve':votes>=5}
 if mode=='mixed':
  u=v['component_count']
  bands.update(local_component=(u<=25)&(u>0),medium_component=(u>25)&(u<=500),large_component=u>500)
 for arm,include in (('all',bands['all']),('offaxis',v['arm']),('supported_late',~v['arm'])):
  for stage in ('base','final'):
   for a in ANCHORS:
    origin=v['whole_'+a+'_'+stage];direct=known[origin]
    for s in scopes(mode)[1:]:
     x=v[s+'_'+a+'_'+stage]
     same=(x[:,:,None]==origin[:,None,:]).any(2)
     changed=x!=origin
     for name,b in bands.items():
      take=include&b
      if not take.any():continue
      c=v[s+'_count'][take]
      tables['exposure'].append(dict(mode=mode,panel=arm,anchor=a,stage=stage,method=s,band=name,
       queries=int(take.sum()),voters=int(votes[take].sum()),exposed=int((votes[take]>0).sum()),
       reference_members=int(c.sum()),max_reference=int(c.max()),supported=int(direct[take].sum()),
       unfamiliar=int((~direct[take]).sum()),d_supported=int((known[x[take]]!=direct[take]).sum()),
       moved_direct=int((changed[take]&direct[take]).sum()),changed=int(changed[take].sum()),
       queries_changed=int(changed[take].any(1).sum()),membership=int((~same[take]).any(1).sum()),
       replaced=int((~same[take]).sum()),leaders=int(changed[take,0].sum())))
def evidence(data,known,meta,z,guard,tables):
 for mode,v in data.items():
  augment=before.EXTRA if mode=='forward'else()
  for arm in ARMS:
   levels=post.eligible(mode)if arm=='supported_late'else post.examples(mode)
   for level in (*levels,*augment):
    d=before.subset(mode,arm,level,meta,z,v['index'],guard)
    assert np.all(known[d.t]==(arm=='supported_late'))
    for a in ANCHORS:
     for stage in ('base','final'):
      header=dict(mode=mode,panel=arm,anchor=a,stage=stage,**before.basic(d))
      result={s:audit.accuracy(d,v[s+'_'+a+'_'+stage])for s in scopes(mode)}
      for s,x in result.items():
       if arm=='supported_late':equal(x.rank,result['whole'].rank)
       tables['metrics'].append(dict(**header,method=s,**x.measures))
       if arm=='offaxis'and stage=='final'and level in ('identity','new_scaffold'):
        for t in d.active_targets:
         here=d.t==t
         tables['receptors'].append(dict(mode=mode,scope=level,anchor=a,method=s,protein=d.acc[t],
           active=int((here&(d.y==1)).sum()),weak=int((here&(d.y==0)).sum()),A=int((here&x.A).sum()),
           W=int((here&x.W).sum()),credit=float(x.protein[t]/len(d.valid))))
      if arm=='offaxis':
       comparisons=[(s,'whole')for s in scopes(mode)[1:]]
       if mode=='mixed':comparisons.append(('voters','component'))
       tables['effects'].extend(post.paired(d,result,comparisons,header))
  print('verified',mode,len(tables['metrics']),len(tables['effects']),flush=True)
def run():
 record,known,src=validate(verify());dest=output()/'assessment';f=dest/'report.json'
 if f.exists():
  note=load(f);assert note['source']==src
  for k,h in note['files'].items():pin(dest/(k+'.tsv'),h)
  print('prior',sha(f));return
 tables=defaultdict(list)
 for mode,v in record.items():perturb(v,mode,known,tables)
 # Only sealed predictions and approved compact development observations enter this step.
 meta,z=audit.labels(False);guard,risk=before.load_guard(False);equal(risk,~known)
 evidence(record,known,meta,z,guard,tables)
 dest.mkdir(exist_ok=True,parents=True)
 files={k:audit.export(dest/(k+'.tsv'),v)for k,v in tables.items()}
 text(f,dict(source=src,files=files,counts={k:len(v)for k,v in tables.items()}))
 print('committed',sha(f))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 run()

