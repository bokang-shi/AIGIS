"""Post-pilot sensitivity. Re-use all six prior peer assignments, then score the sealed options.

The full supplied-library results have already been inspected. This is
development sensitivity, not a preregistered confirmation.
"""
from joint_panel_audit18 import *
import joint_panel_decision18 as rules
from joint_panel_apply18 import MODES
import time
BIND='423d16f0e0ed7427803916ed383ed6e0abeb84945d05cc2c79db96674d1772c8'
PRIOR=('sure_dual_agree','early_dual','historical','series','rank_gain')
PRIMARY=('correct','locked','change','mix','broad','pulse','proof','rebalance','low_confidence','single_vote')
FILES=('joint_panel_decision18.py','joint_panel_lane18.py','joint_panel_policy18.py','joint_panel_response18.py',
       'joint_panel_decide18.py','first_ballot18.py','joint_panel_audit18.py','joint_panel_apply18.py','joint_novel_api18.py')
DEST='extension'
def roots(local):
 a=folder(local)
 l=a.parents[1]/'remote/publication/results/library_response'if local else directory()
 return a,l
def history(local):
 a,l=roots(local);path=a/'first_study/local.npz';log=path.with_suffix('.json')
 assert sha(log)==BIND
 card=jsonread(log);assert card['axis']==AXIS and card['source']==SIG and card['training']==MODEL
 assert sha(path)==card['header']and sha(a/'registration.npz')==card['registration']
 assert sha(l/'first_study/mixed.json')==card['provenance']
 assert sha(HERE/'first_ballot18.py')==card['implementation']['first_ballot18.py']
 raw=read(path)
 for k,v in raw.items():assert stamp(v)==card['fields'][k]
 np.testing.assert_array_equal(raw['index'],np.arange(47751))
 registration=read(a/'registration.npz','sources','origin','novel')
 for k in ('sources','origin'):np.testing.assert_array_equal(raw[k],registration[k])
 return raw,registration
def forecast_input(mode,local=False):
 a,l=roots(local);packed,groups=history(local)
 files=[l/s/(mode+'.json')for s in ('direct','decisions')]
 card,seal0=[jsonread(f)for f in files]
 receipt=l/'report'/mode/'checks.json'
 decision=jsonread(receipt)
 assert decision['orders']==sha(files[1]) and decision['signatures']==seal0['signature']
 assert decision['signatures']['inputs']['direct']==sha(files[0]) and decision['packet']==PACKET
 assert decision['signatures']['conditions']==card['mode']==mode
 assert card['data']==sha(files[0].with_suffix('.npz'))
 assert local or seal0['data']==sha(files[1].with_suffix('.npz'))
 d=read(files[0].with_suffix('.npz'))
 for k,v in d.items():assert stamp(v)==card['fields'][k]
 ids=d.pop('index')
 expected=np.arange(len(groups['sources']))
 if mode.startswith('forward'):expected=expected[groups['novel']]
 np.testing.assert_array_equal(ids,expected)
 if local:
  from joint_panel_diagnose18 import inputs0
  assert mode=='mixed'
  args,oldix,r=inputs0()
  np.testing.assert_array_equal(ids,oldix)
  orders={k:r[k].astype('i2')for k in PRIOR}
  known=args[2];peers,sim=args[-2:]
 else:
  orders=read(files[1].with_suffix('.npz'),*PRIOR,'ids')
  np.testing.assert_array_equal(ids,orders.pop('ids'))
  index,known,peers,sim,assignment,anchors=frame(mode,False)
  assert stamp(peers)==card['graph']and assignment==card['assignment']
  np.testing.assert_array_equal(ids,index)
  for k in PRIOR[:2]:np.testing.assert_array_equal(orders[k],anchors[k])
 for k,v in orders.items():assert stamp(v)==seal0['hashes'][k]
 args=(*[orders[k].astype('i4')for k in PRIOR[:2]],known,d,packed['original'][ids],packed['solo'][ids],peers[ids],sim[ids])
 copies=rules.forecast(*args)
 for q in (np.r_[12,19,19,len(ids)-1],np.random.default_rng(810772).permutation(len(ids))[:99]):
  data=tuple(v[q]if j not in (2,3)else v if j==2 else {k:h[q]for k,h in v.items()}for j,v in enumerate(args))
  for k,y in rules.forecast(*data,batch=37).items():np.testing.assert_array_equal(copies[k][q],y)
 result={**orders,**{k:v.astype('i2')for k,v in copies.items()}}
 return ids,result,sha(receipt)
def groups(panel,mask,meta,y,ids,orders,mode):
 d=pack_panel(panel,mask,meta,y,ids)
 core=dict(mode=mode,panel=panel,scope=mask,**d.rows,studies=d.papers)
 a={k:accuracy(d,v)for k,v in orders.items()}
 stats=[dict(**core,method=k,**z.measures)for k,z in a.items()]
 tests=[(k,b)for k in PRIMARY for b in PRIOR[:2]]
 tests.extend([('broad','motion'),('broad','mix'),('mix','tail_control'),('mix','single_vote'),('mix','solo_vote'),
               ('proof','change'),('pulse','proof'),('mix','historical'),('broad','historical'),('motion','early_dual')])
 deltas=[a[k].ap-a[b].ap for k,b in tests]
 lo,hi,g=intervals(d.group,deltas)
 effects=[]
 for i,(k,c)in enumerate(tests):
  x,b=a[k],a[c];u=x.measures;v=b.measures
  te=x.protein-b.protein;leader=np.argmax(np.abs(te))
  keep=~np.isin(d.valid,d.q[d.t==leader]);delta=deltas[i]
  effects.append(dict(**core,method=k,reference=c,map10=u['map10'],base=v['map10'],delta=delta.mean(),
     lo=lo[i],hi=hi[i],groups=g,gain_A=int((x.A&~b.A).sum()),loss_A=int((b.A&~x.A).sum()),
     gain_W=int((x.W&~b.W).sum()),loss_W=int((b.W&~x.W).sum()),
     study_delta=u['study']-v['study'],macro_delta=u['macro']-v['macro'],
     dA=u['A']-v['A'],dW=u['W']-v['W'],target_delta=u['targets']-v['targets'],
     influence=str(d.acc[leader])if np.abs(te).max()>0 else'',after=float(delta[keep].mean())if keep.any()else''))
 targets=[]
 if panel=='offaxis'and mask in ('identity','new_scaffold','hard'):
  for k in (*PRIMARY,*PRIOR,'motion','tail_control','double','solo_vote','expanded'):
   for t,n in zip(d.active_targets,d.totals,strict=True):
    mask0=d.t==t
    recovered=a[k].rank[mask0&a[k].A]
    targets.append(dict(mode=mode,panel=panel,scope=mask,method=k,protein=d.acc[t],active=n,
       weak=int((mask0&(d.y==0)).sum()),A=int((mask0&a[k].A).sum()),W=int((mask0&a[k].W).sum()),
       first=int((recovered==1).sum()),map_credit=float(a[k].protein[t]/len(a[k].ap))))
 return stats,effects,targets
def score(mode,journal,ids,orders,local=False):
 registry,y=labels(local)
 keys=['summary','effects','receptors']
 tables={k:[]for k in keys}
 for panel,masks in registry['roles'].items():
  for mask in masks:
   if mask.startswith(('new_scaffold','strict_excluded'))!=mode.startswith('forward'):continue
   if local and(mask not in ('identity','no_leader')or panel!='offaxis'):continue
   g=groups(panel,mask,registry,y,ids,orders,mode)
   for tag,v in zip(keys,g,strict=True):tables[tag]+=v
 if local:
  print([(k['method'],k['map10'])for k in tables['summary']if k['scope']=='identity'and k['method']in PRIMARY]);return
 checks=jsonread(journal);assert all(stamp(q)==checks['orders'][k]for k,q in orders.items())
 out={k:export(journal.parent/(k+'.tsv'),rows)for k,rows in tables.items()}
 write(journal.parent/'checks.json',dict(orders=sha(journal),input=checks['basis'],job=os.environ['PBS_JOBID'],
       contract=PACKET,outputs=out,rows={k:len(v)for k,v in tables.items()}))
 print('completed',mode,{k:len(v)for k,v in tables.items()},flush=True)
def run(mode,local):
 ids,orders,receipt=forecast_input(mode,local)
 if local:score(mode,None,ids,orders,True);return
 dest=directory()/DEST/mode;dest.mkdir(parents=True,exist_ok=True)
 record=dest/'orders.json'
 save=dest/'top.npz'
 info=dict(panel=mode,prior=receipt,ballot=BIND,packet=PACKET,code={k:sha(HERE/k)for k in FILES})
 signatures=dict(orders={k:stamp(v)for k,v in orders.items()},subjects=stamp(ids),basis=info)
 if record.exists():
  previous=jsonread(record)
  assert previous==dict(**signatures,data=sha(save))
 else:
  write(save,**orders,index=ids)
  write(record,dict(**signatures,data=sha(save)))
 score(mode,record,ids,orders)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,default=1,choices=range(1,len(CONDITIONS)+1))
 p.add_argument('--probe',action='store_true')
 s=p.parse_args();run(CONDITIONS[s.slot-1],s.probe)
