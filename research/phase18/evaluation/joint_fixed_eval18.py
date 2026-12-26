"""Joint enrichment evaluation against signed whole-library and local controls."""
from joint_scope_inputs18 import *
import joint_scope_eval18 as prior
import joint_fixed_rank18 as job
from collections import defaultdict
equal=prior.equal
OPTIONS=job.method.OPTIONS
def join():
 v,k,s=prior.validate(verify())
 _,base=job.prior(k)
 root=job.preset.root()
 cards={};batch=defaultdict(list)
 for slot in range(1,5):
  mode,lo,hi=job.part(slot)
  p=root/f'block{slot}.json';doc=load(p)
  assert doc['source']==dict(job.contract(slot),prior=base)
  cards[p.name]=sha(p)
  a=read(pin(p.with_suffix('.npz'),doc['file']))
  assert doc['arrays']=={n:digest(y)for n,y in a.items()}
  assert set(a)=={'index','arm','origin','voters'}|{n+'_'+key+'_'+stage for n in OPTIONS for key in ANCHORS for stage in ('base','final')}
  assert all(len(y)==hi-lo for y in a.values())
  for name in ('index','arm','origin'):equal(a[name],v[mode][name][lo:hi])
  equal(a['voters'],v[mode]['voters_count'][lo:hi])
  for option in OPTIONS:
   for anchor in ANCHORS:
    tag=option+'_'+anchor
    for stage in ('base','final'):
     x=a[tag+'_'+stage];b=v[mode]['whole_'+anchor+'_'+stage][lo:hi]
     prior.locked(x,b,k)
     equal(x[a['voters']==0],b[a['voters']==0])
     if stage=='final':assert np.any(x!=b,1).sum()==doc['changes'][tag]
    equal(np.sort(a[tag+'_base'],axis=1),np.sort(a[tag+'_final'],axis=1))
  batch[mode].append(a)
 checks={}
 for mode,parts in batch.items():
  added={key:np.concatenate([x[key]for x in parts])for key in parts[0]if key.endswith(('_base','_final'))}
  checks[mode]={k:digest(y)for k,y in added.items()};v[mode].update(added)
 summary=output()/'assessment/report.json'
 assert load(summary)['source']==s
 return v,k,dict(prior=base,blocks=cards,scope=sha(summary),plan=sha(job.preset.PLAN),audit=sha(Path(__file__)),orders=checks)
def metrics(v,mode,known,meta,z,guard,tables):
 extra=prior.before.EXTRA if mode=='forward'else()
 names=(*prior.scopes(mode),*OPTIONS)
 for arm in ARMS:
  levels=prior.post.examples(mode)if arm=='offaxis'else prior.post.eligible(mode)
  for scope in (*levels,*extra):
   d=prior.before.subset(mode,arm,scope,meta,z,v['index'],guard)
   assert (known[d.t]==(arm=='supported_late')).all()
   for anchor in ANCHORS:
    for stage in ('base','final'):
     header=dict(mode=mode,panel=arm,anchor=anchor,stage=stage,**prior.before.basic(d))
     result={s:prior.audit.accuracy(d,v[s+'_'+anchor+'_'+stage])for s in names}
     for key,x in result.items():
      if arm=='supported_late':equal(x.rank,result['whole'].rank)
      tables['metrics'].append(dict(**header,method=key,**x.measures))
      if arm=='offaxis'and stage=='final'and scope in ('identity','new_scaffold'):
       for t in d.active_targets:
        mask=d.t==t
        tables['receptors'].append(dict(mode=mode,scope=scope,anchor=anchor,method=key,protein=d.acc[t],active=int((mask&(d.y==1)).sum()),
          weak=int((mask&(d.y==0)).sum()),A=int((x.A&mask).sum()),W=int((x.W&mask).sum()),
          gain=int((mask&x.A&~result['whole'].A).sum()),lost=int((mask&~x.A&result['whole'].A).sum()),
          credit=float(x.protein[t]/len(d.valid))))
     if arm=='offaxis':
      contrasts=[(name,b)for name in OPTIONS for b in ('whole','voters')]+[('historical','zero')]
      tables['effects'].extend(prior.post.paired(d,result,contrasts,header))
def change(v,mode,known,tables):
 keep=v['voters_count']>0
 for title,test in [('all',np.ones(len(keep),bool)),('offaxis',v['arm']),('supported_late',~v['arm'])]:
  for anchor in ANCHORS:
   for stage in ('base','final'):
    b=v['whole_'+anchor+'_'+stage][test]
    k=known[b]
    for opt in OPTIONS:
     x=v[opt+'_'+anchor+'_'+stage][test]
     prior.locked(b,x,known)
     changed=b!=x
     hits=(b[:,:,None]==x[:,None,:]).any(2)
     tables['exposure'].append(dict(mode=mode,panel=title,anchor=anchor,stage=stage,method=opt,queries=len(b),
       active_voters=int(keep[test].sum()),supported=int(k.sum()),unfamiliar=int((~k).sum()),
       moved_direct=int((k&changed).sum()),role_drift=int((known[x]!=k).sum()),changes=int(changed.sum()),
       affected=int(changed.any(1).sum()),leaders=int(changed[:,0].sum()),membership=int((~hits).any(1).sum()),
       replaced=int((~hits).sum())))
def run():
 records,k,src=join()
 dest=job.preset.root()/'assessment';note=dest/'report.json'
 if note.exists():
  previous=load(note);assert previous['source']==src
  for m,h in previous['files'].items():pin(dest/(m+'.tsv'),h)
  print('committed',sha(note));return
 tables=defaultdict(list)
 for mode,v in records.items():change(v,mode,k,tables)
 # No evaluation evidence is opened until all matched orders are verified.
 meta,z=prior.audit.labels(False);guard,risk=prior.before.load_guard(False);equal(k,~risk)
 for mode,v in records.items():
  metrics(v,mode,k,meta,z,guard,tables)
  print('verified',mode,len(tables['metrics']),flush=True)
 dest.mkdir(exist_ok=True,parents=True)
 files={m:prior.audit.export(dest/(m+'.tsv'),x)for m,x in tables.items()}
 text(note,dict(files=files,source=src,counts={m:len(t)for m,t in tables.items()}))
 print('sealed',sha(note))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 run()

