"""Produce immutable experimental mixed decisions using committed inputs."""
from rank_depth_data18 import *
from rank_depth_freeze18 import audit
from rank_depth18 import rescue,VIEWS,PROTECTED
from rank_depth_screen18 import metrics0
from rank_depth_cues18 import full
import argparse
BLOCKED='blocked'
COMMON='common'
PAIRED=('rich','unoriented','portable','balanced')
INCOMING=('corrected','teacher','breadth')
UPSTREAM=('plain','narrow','consensus12','consensus184')
def run_api(s,d,short=False):
 assert XFR==VIEWS and SUB==PROTECTED
 if short:
  d=dict(d,narrow=d['consensus12'],top=d['top'][:,:2],heads=d['heads'][:,:6])
 def forward(j,options=True):
  return rescue(d['corrected'][j],s.direct,*(d[k][j]for k in ('union','c','ids','slot','positive','weak','score','top','heads')),
     narrow=d['narrow'][j]if options else None,controls=options)
 forecasts=forward(slice(None))
 ranks=np.random.default_rng(9917).permutation(s.n)[:1287]
 # A prediction must not depend on position, peers, duplicate or batch size.
 for test in (np.r_[s.n-1,0,s.n//2,s.n//2],ranks,np.array([111])):
  for v in (True,False):
   x=forward(test,v)
   for key,pred in x.items():sm.same(pred,forecasts[key][test])
 # No measured response heads or teacher ranks should enter the narrow
 # isolated placement decision. Scramble both and re-check exact parity.
 k=ranks[:803];old=d['c']
 shift={key:a[k]for key,a in d.items()}
 shift['c']=old[k[::-1]]
 shift['corrected']=d['teacher'][k]
 other=rescue(shift['corrected'],s.direct,*(shift[u]for u in ('union','c','ids','slot','positive','weak','score','top','heads')),
    narrow=shift['narrow'])
 sm.same(forecasts['depth_block_only'][k],other['depth_block_only'])
 for key,v in forecasts.items():
  p=d['narrow']if key=='depth_block_only'else d['corrected']
  assert v.dtype==np.int32
  included=(p[:,:,None]==v[:,None,:]).any(2)
  for mask in (s.direct[p],~s.direct[p]):
   prefix=mask&(mask.cumsum(1)==1)
   assert np.all(included[prefix])
  added=~(v[:,:,None]==p[:,None,:]).any(2)
  assert not s.direct[v[added]].any()
  assert added.sum(1).max()<=4
  if key=='depth_confident':sm.same(v[:,:2],p[:,:2])
  elif key not in ('depth_protected','depth_selective','depth_block_only'):sm.same(v[:,:3],p[:,:3])
 return {**forecasts,**{k:d[k]for k in (*INCOMING,*UPSTREAM)}}

def validate_codes(c):
 assert c['freeze']==audit() and c['axis']==FULL and c['guard']==GATE_SHA
 for p,h in c['module'].items():assert sha(H/p)==h,p
 return c

def computed(s,d,bank,info):
 assert bank in (BLOCKED,COMMON,*PAIRED)
 orders=run_api(s,d,short=bank!=BLOCKED)
 folder=STORE/s.name;file=folder/(bank+'.npz');table=file.with_suffix('.tsv');receipt=file.with_suffix('.json')
 q=observations(s)
 rows=[]
 for k,p in orders.items():
  m=metrics0(s,p,q)
  hit=sc._pair_rank(p,s.q,s.t)
  group=sc._query_metrics(s.n,s.q,s.y,hit)
  keep=group['active']>0
  m.update(capped=np.nanmean(group['map10'][keep]),recall10=np.nanmean(group['recall10'][keep]),
    any10=count(group['hits']),dual_evaluable=count(q.both),transfers=count(~s.direct[p]))
  reference=d['narrow']if k=='depth_block_only'else d['corrected']
  extra=~(p[:,:,None]==reference[:,None,:]).any(2)
  m.update(replacements=count(extra),affected=count(extra.any(1)),changed=count((p!=reference).any(1)))
  rows.append(dict(panel=s.name,bank=bank,policy=k,**m))
 assert [u for u in rows if u['policy']=='depth_protected'][0]['DA']==[u for u in rows if u['policy']=='corrected'][0]['DA']
 signature0={k:sm.stamp(v.astype('i4'))for k,v in orders.items()}
 keys=dict(freeze=audit(),axis=FULL,guard=GATE_SHA,panel=s.name,arm=bank,rows=s.n,source=s.source,basis=info,
      module={k:sha(H/k)for k in ('rank_depth_freeze18.py','rank_depth_launch18.py','rank_depth_screen18.py','coactive18.py','score18.py')
              +(('rank_depth_chem18.py',)if bank in PAIRED else())},hashes=signature0)
 if receipt.exists():
  p0=sm.load(receipt)
  assert p0==dict(**keys,table=sha(table),orders=sha(file))
  return orders
 sm.save(file,**{k:v.astype('i2')for k,v in orders.items()},query_origin=s.back,fold=s.fold,
     axis_sha256=FULL,source_sha=s.source,supported=s.direct)
 tsv(table,rows)
 saved=load(file,*orders)
 for key,p in orders.items():sm.same(saved[key],p)
 sm.dump(receipt,dict(**keys,table=sha(table),orders=sha(file)))
 print(s.name,bank,sha(receipt))
 print(pd.DataFrame(rows)[['policy','map10','A','W','DA','TA','dual','affected']].round(6).to_string(index=False),flush=True)
 return orders

def admitted(s,bank):
 file=STORE/s.name/(bank+'.npz')
 c=validate_codes(sm.load(file.with_suffix('.json')))
 assert c['panel']==s.name and c['source']==s.source and c['arm']==bank and c['rows']==s.n
 assert sha(file)==c['orders']and sha(file.with_suffix('.tsv'))==c['table']
 z=load(file)
 sm.same(z.pop('query_origin'),s.back);sm.same(z.pop('fold'),s.fold);sm.same(z.pop('supported'),s.direct)
 assert str(z.pop('axis_sha256'))==FULL and str(z.pop('source_sha'))==s.source
 assert c['hashes']=={k:sm.stamp(v.astype('i4'))for k,v in z.items()}
 return z,sha(file.with_suffix('.json'))

if __name__=='__main__':
 if not __debug__:raise RuntimeError('Requires checks')
 p=argparse.ArgumentParser()
 p.add_argument('name',choices=HELD)
 p.add_argument('--arm',choices=PAIRED)
 a=p.parse_args();audit()
 s,d,origin=panel_data(a.name,signature())
 if a.arm:
  from rank_depth_chem18 import chemistry
  e,receipt=chemistry(s,d,origin,a.arm)
  computed(s,e,a.arm,receipt)
 else:
  for k in (BLOCKED,COMMON):
   computed(s,d,k,origin)
   admitted(s,k)
