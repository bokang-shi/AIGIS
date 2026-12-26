"""Independent evaluation of identical late-role decisions and ablations."""
from alignment_consume18 import *
from alignment_extended18 import PROOF,extension,wide_inputs,WORK as EXTENDED
import alignment_compete18 as competition
from rank_spatial_input18 import full
from score18 import _query_metrics
EXTRA='638cbb85d12fd55ee95aaed3f64cbee365abe63cd17a2143731c84a8d8214152'
LOCATION=HISTORY.parent/'alignment_wide'
OUTPUT=CACHE/'decisions'
SIGNALS=('orientation','scrambled','sign','without_sign')
def pull(name,kind,verify_only=False):
 if name=='offaxis':return obtain(name,kind)
 cfg=extension(EXTRA)
 origin,ids=wide_inputs(cfg,kind)
 references=meta(CONSUMER)
 assert cfg['packet']==references['packet'] and references['plan']==LOCK
 _,group,avail,*_=history()
 n,k=ids.shape
 packed=None if verify_only else np.empty((n,k,len(SCORES)),'i1')
 rows=[]
 for index,case in enumerate(EXTENDED,1):
  if case[:2]!=(name,kind):continue
  z,w=bind(LOCATION,case,index,origin,ids,group,avail,cfg,EXTRA)
  assert z['kernel']==references['rows'][0]['kernel']
  if not verify_only:packed[w['index']]=w['scores']
  rows.append(z);del w
 assert sum(x['rows']for x in rows)==len(origin)
 return SimpleNamespace(name=name,method=kind,origin=origin,ids=ids,packed=packed,records=rows)

def parameters(d,level='both'):
 assert level in ('first','both','plain','proposals')
 n=len(d.ix)
 s=d.s;x=d.x;a=d.anchors;t=d.timeline
 z=dict(known=s.direct,base=d.prior['strict_all_base'],prior=d.prior['strict_all_prior'],sure=d.prior['strict_all_prior_sure'],
     supported=a['joint_refine'],sparing=a['joint_sparing'],single=a['single_refine'],single_safe=a['single_sparing'],
     confidence=a['joint_confidence'].astype('f'),confidence_one=a['single_confidence'].astype('f'),
     site=t['standard'][:,:12],projection=t['projection'][:,:12],fixed=t['shared_static'][:,:12],closed=t['closed_only'][:,:12],
     empirical=d.empirical[:,:12],union=x['union'],calibration=x['scores'].astype('f'),chemistry=x['v'].astype('f'),
     relative=x['relative'].astype('f'),margin=x['margin'].astype('f'))
 proof={}
 for var,key in (('shared','shared'),('timed','time_conditional')):
  if level=='plain':
   z[var]=t[key][:,:12]
   continue
  if level=='proposals':
   if d.name=='offaxis':z[var]=t[key]
   else:z[var]=wide_inputs(extension(EXTRA),key)[1]
   continue
  pool=pull(d.name,key)
  sm.same(pool.origin,d.ix);sm.same(pool.ids[:,:12],t[key][:,:12])
  depth=12 if level=='first'else 184
  z[var]=pool.ids[:,:depth];z[var+'_scores']=pool.packed[:,:depth]
  proof[key]=pool.records
  del pool;gc.collect()
 meta0=dict(inputs={k:sm.stamp(v)for k,v in z.items()},offer=d.offer_files,records=proof)
 return z,meta0

def issue(d,inputs,methods):
 orders=competition.compete(**inputs,methods=methods)
 n=len(d.ix);take=np.r_[0,0,n-1,44,17,43,0,np.random.default_rng(7007).integers(n,size=29)]
 repeat=competition.compete(**{k:v if k=='known'else v[take]for k,v in inputs.items()},methods=methods,batch=9)
 for k,p in orders.items():sm.same(p[take],repeat[k])
 for rule,key in [('fixed','strict_all_base'),('sure','strict_all_prior_sure'),('explore','strict_all_prior')]:
  if rule in orders:sm.same(orders[rule],substitute(d.orders[key],d.s.direct,d.anchors['joint_refine']))
 if 'balanced'in orders:
  known=d.s.direct
  pos=known[orders['balanced']]
  for k in ('static','no_timeline','no_contact','no_chemistry','recruit','conditional',*SIGNALS):
   if k in orders:
    sm.same(pos,known[orders[k]]);sm.same(orders[k][pos],orders['balanced'][pos])
 return orders

def overview(d,orders):
 s=d.s
 rows=[]
 for k,p in orders.items():
  r=rank(d,p);q=s.q;y=s.y;t=s.t
  for label,mask in d.scopes.items():
   active=mask&(y==1);weak=mask&(y==0)
   hits=active&(r>0);neg=weak&(r>0)
   m=_query_metrics(s.n,q[mask],y[mask],r[mask]);positive=m['active']>0
   c=np.bincount(t[active],minlength=len(s.direct));h=np.bincount(t[hits],minlength=len(s.direct))
   rows.append(dict(panel=d.name,scope=label,method=k,positive=int(positive.sum()),active=count(active),weak=count(weak),
      A=count(hits),W=count(neg),map10=m['map10_all'][positive].mean(),recall=m['recall10'][positive].mean(),
      hit1=m['hit1'][positive].mean(),targets=count(h),macro=(h[c>0]/c[c>0]).mean(),without_first=int(h.sum()-h.max()),
      transfer_head=count(~s.direct[p[:,0]]),transfer_slots=count(~s.direct[p])))
 return rows
def inspect(name,level):
 d=attach(materials(name));args,proof=parameters(d,level)
 keys=tuple(k for k in competition.TAGS if level in ('first','both')or k not in SIGNALS)
 orders=issue(d,args,keys)
 stats=pd.DataFrame(overview(d,orders))
 view=stats[stats.scope=='identity'].copy()
 alt='no_leader'if name=='offaxis'else'rare'
 sub=stats[stats.scope==alt]
 view[alt]=view.method.map(dict(zip(sub.method,sub.map10)))
 print(name,view[['method','map10','hit1','A','W','targets',alt,'transfer_head']].round(5).to_string(index=False),flush=True)
 return stats
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('names',nargs='+',choices=PANELS)
 p.add_argument('--level',default='both',choices=('plain','first','both','proposals'))
 args=p.parse_args()
 for name in args.names:inspect(name,args.level);gc.collect()
