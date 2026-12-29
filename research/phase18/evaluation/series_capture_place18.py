"""Forecast the two signed anchor interventions in six graph conditions."""
from series_capture_merge18 import *
from series_capture_decide18 import ANCHORS,SPONSOR,decide
from series_rare18 import rarity
RATES='5370ae79246190e84999ee75f247134132ce7f6523e990cb12657d7492f577b8'
PREFIX='13e270cfcb82c000e7f9a391bb7c30945d8abf8c4106c1b1d4ec0ab4221311d5'
def target(mode):return root()/'placement'/mode
def foundation(mode,local=False):
 f,h=packets(local)
 path=roots.locations(local)[1]/'publication/models/market/rates.npz'
 rates=read(pin(path,RATES),'known','site_counts','cover_standard_counts')
 names=[k+SPONSOR for k in ANCHORS]
 data=read(f,'origin','arm','known',*names)
 np.testing.assert_array_equal(rates['known'],data['known'])
 times=read(h,'index','origin','arm',*names)
 prefix=read(pin(roster(local)/'prefix.npz',PREFIX),'origin','arm','queue')
 index=times['index']
 for k in ('origin','arm'):
  np.testing.assert_array_equal(data[k],prefix[k])
  np.testing.assert_array_equal(data[k][index],times[k])
 prior=rarity(rates['site_counts'],rates['cover_standard_counts'])
 cohort=times if base(mode)=='forward'else data
 anchor={k:cohort[k+SPONSOR]for k in ANCHORS}
 graph=groups(local)[mode]
 if base(mode)=='forward':np.testing.assert_array_equal(graph.rows,index)
 else:np.testing.assert_array_equal(graph.rows,np.arange(N))
 # Only binary, pre-approved links enter sponsorship.
 peer=np.full((len(graph.rows),12),-1,'i4')
 i,j=graph.knn.nonzero();peer[i,np.arange(len(i))-graph.knn.indptr[i]]=j
 assert (graph.members==(peer>=0).sum(1)).all()
 candidate=(~data['known'],prior,prefix['queue'],graph.rows,peer,(peer>=0).astype('f'))
 return anchor,candidate
def call(mode,local=False):
 d=target(mode)
 h=load(d/'receipt.json')
 assert h['source']==compile_source(mode)
 return h,pin(d/'decisions.npz',h['orders'])
def compile_source(mode):
 return dict(parent=sha(directory(mode)/'receipt.json'),family=sha(directory(base(mode))/'receipt.json'),rates=RATES,
  prefix=PREFIX,orders=RECORD,later=LATER,graph=GRAPH,mode=mode,
  code={k:sha(HERE/k)for k in ('series_capture_place18.py','series_capture_decide18.py','series_rare18.py',
   'series_route18.py','series_capture_merge18.py','CAPTURE_ALLOCATION.md')})
def runtime(mode):
 started=time.monotonic()
 parent,path=registered(mode)
 _,original=registered(base(mode))
 cfg=compile_source(mode)
 d=target(mode);log=d/'receipt.json';dest=d/'decisions.npz'
 if log.exists():
  call(mode);print('verified',mode);return
 anchor,args=foundation(mode)
 with np.load(path)as z:
  np.testing.assert_array_equal(z['rows'],args[3])
  np.testing.assert_array_equal(z['axis'],np.flatnonzero(args[0]))
  proposals={k:z[k][:,:24].copy()for k in depths(mode)}
 if 'molecule'not in proposals:proposals['molecule']=read(original,'molecule')['molecule'][:,:24].copy()
 assert set(proposals)==set(METHODS)
 assert all(v.shape==(len(args[3]),24)for v in proposals.values())
 methods={};decisions={};capacity={};test=0
 for key,x in anchor.items():
  print('forecast',mode,key,len(x),flush=True)
  y,z=decide(x,*args,proposals)
  idx=np.r_[4,8,len(x)-1,0,8,22]
  trial,_=decide(x[idx],*args[:3],*(v[idx]for v in args[3:]),{k:v[idx]for k,v in proposals.items()})
  fields={}
  for version,m in y.items():
   np.testing.assert_array_equal(trial[version],m[idx]);test+=idx.size*10
   fields[version]=dict(digest=stamp(m),changed=int((x!=m).sum()),queries=int(np.any(x!=m,axis=1).sum()))
   decisions[key+'__'+version]=m
  methods[key]=fields
  capacity[key]={h:dict(slots=int(v.sum()),queries=int(v.any(1).sum()))for h,v in z.items()}
 save(dest,rows=args[3],**decisions)
 text(log,dict(source=cfg,orders=sha(dest),methods=methods,rows=len(args[3]),capacity=capacity,probe=test,
    seconds=time.monotonic()-started,job=os.environ['PBS_JOBID']))
 print('committed',mode,sha(log),flush=True)
def simulate():
 for mode in MODES:
  anchor,args=foundation(mode,True)
  q=np.arange(min(193,len(args[3])))
  r,prior,lib=args[:3];rng=np.random.default_rng(108)
  available=np.flatnonzero(r)
  ids={k:np.stack([rng.choice(available,24,replace=False)for j in q]).astype('i2')for k in METHODS}
  ids['paired'][:9]=-1;ids['family'][2:9]=-1
  for k,x in anchor.items():
   y,m=decide(x[q],r,prior,lib,*(v[q]for v in args[3:]),ids)
   assert len(y)==29
   for name,z in y.items():
    if name.endswith(('_priority','_corroborated'))or name=='pair_and_family':
     np.testing.assert_array_equal(z[~m['priority']],x[q][~m['priority']])
   # No eligible peer means no intervention.
   keep,_=decide(x[q],r,prior,lib,args[3][q],np.full_like(args[4][q],-1),np.zeros_like(args[5][q]),ids)
   assert all(np.array_equal(z,x[q])for z in keep.values())
  print('checked',mode,len(y),len(q),flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,choices=range(1,7));p.add_argument('--probe',action='store_true')
 opt=p.parse_args()
 if opt.probe:simulate()
 else:runtime(MODES[opt.slot-1])

