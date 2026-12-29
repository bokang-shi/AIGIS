"""Blind replay of historical choice models over all remaining proteins.

Sealed direct roles stay fixed at each of the 10 final positions, for both
high-coverage and established-target anchors. The same anchors are used
under placebo reassignment. Only the supporting graph is changed.
"""
from series_dense_io18 import *
from series_dispatch18 import *
import series_paced_fit18 as training
from series_paced_fit18 import input_files,PINS
# Read only the accelerated release. Unqualified dense helpers also define archive and log_path.
def archive():return training.archive()
def log_path(slot):return training.log_path(slot)
from series_fields18 import Comparison
import joint_panel_apply18 as cohort
from types import SimpleNamespace
import gc
CONDITIONS=cohort.CONDITIONS
CUSTODY='8bef39c1d0cfd736c874e3061f213d7b9f5fd4eb63b71c76858e6eed9caafab2'
PRIOR={'mixed':'e9c26cca3b6e6cc33e3fd0a103cd4ef982525c66633a262d3a41f191910b3cde',
       'forward':'f0c612db950b114a2b44a7924c3e55c1726567b2af11d9066ea56b75cef2a035'}
def base(mode):return 'forward'if mode.startswith('forward')else'mixed'
def blend_source(mode,local=False):
 d=locations(local)[-1]/'series_context'/base(mode)
 note=load(pin(d/'orders.json',PRIOR[base(mode)]))
 return d,note
def graph(mode,local=False):
 pin(cohort.SPEC,CUSTODY)
 if mode=='mixed_matched':a=cohort.load_direct(local)
 else:
  f=cohort.custody(['registration','peers'],local)
  v=read(f['peers']);assert tuple(v['methods'])==cohort.MODES
  a=SimpleNamespace(**read(f['registration']),peers=v['ids'],weights=v['scores'])
 n=len(a.origin)
 assert n==47751
 p,s,extra=cohort.graph(a,mode)
 ix=np.arange(n,dtype='i4')
 group=a.cluster
 reps=a.direct_reps
 if base(mode)=='forward':
  ix=ix[a.novel];reps=a.prior_reps;group=None
  assert len(ix)==24495 and len(reps)==21066 and (a.first[reps]==2024).all()
  assert (a.first[ix]==2025).all()and not np.intersect1d(a.cluster[ix],a.cluster[reps]).size
 elif mode=='disjoint':
  ff=cohort.custody(['chemistry'],local)['chemistry']
  group=read(ff,'info')['info'][:,2]
  assert len(np.unique(group))==565
 assert len(reps)==(42800 if group is not None else 21066)
 p=p[ix];s=s[ix]
 ok=(p>=0)&(s>.33)
 r,j=np.nonzero(ok)
 assert np.isin(p[r,j],reps).all()
 if group is not None:assert not (group[ix[r]]==group[p[r,j]]).any()
 d,receipt=blend_source(mode,local)
 assert stamp(ix)==receipt['source']['roster']
 header=dict(subjects=stamp(ix),members=stamp(reps),exclusions=None if group is None else stamp(group),
    graph=stamp(p),weights=stamp(s),earlier=PRIOR[base(mode)],control=extra,rows=len(ix),
    references=len(reps),eligible=int(ok.any(1).sum()),edges=int(ok.sum()))
 return (ix,reps,p,s,group),header
def anchor_data(mode,ix):
 d,receipt=blend_source(mode)
 choices=read(pin(d/'ranks.npz',receipt['data']),'index',*BASES)
 np.testing.assert_array_equal(ix,choices.pop('index'))
 for k,a in choices.items():
  assert stamp(a)==receipt['entrants'][k]and a.shape==(len(ix),10)
  assert a.min()>=0 and a.max()<20429 and (np.diff(np.sort(a,1),axis=1)>0).all()
 return choices
def coefficients():
 assert archive()==locations()[-1]/'first_library/paced'
 assert log_path(1)==archive()/'dense/historical.json'
 path=archive()/'fit/final/receipt.json'
 card=load(path)
 assert card['training_only']and card['contract']['slot']==1
 assert card['contract']['source']==LOCK and card['contract']['raw']==sha(log_path(1))
 assert card['columns']==list(COLUMNS)and set(card['parameters'])==set(LAUNCH)
 for k,h in card['contract']['code'].items():pin(HERE/k,h)
 for k,h in card['files'].items():pin(path.parent/k,h)
 weights={k:np.asarray(card['parameters'][k],'f8')for k in LAUNCH}
 return weights,sha(path)
def materialize():
 all0=np.empty((47751,6,18836),'f2')
 receipts={}
 for slot in range(2,10):
  card,d,f=input_files(slot)
  key,lo,hi=units(slot)
  receipts[prefix(slot)]=sha(log_path(slot))
  assert card['risk']==18836 and np.array_equal(d['origin'],np.arange(lo,hi))
  if slot==2:
   axis=d['axis'];prior=d['prior'];basis=d['basis']
  else:
   np.testing.assert_array_equal(axis,d['axis'])
   np.testing.assert_allclose(prior,d['prior'],rtol=0.,atol=2.e-5)
   np.testing.assert_allclose(np.linalg.svd(basis.T@d['basis'],compute_uv=False),1.,rtol=0.,atol=.002)
  current=np.load(f,mmap_mode='r',allow_pickle=False)
  assert current.dtype==np.float16 and current.shape==(hi-lo,6,18836)
  all0[lo:hi]=current
  del current
  print('read',slot,hi,flush=True)
 return all0,prior,basis,axis,receipts
def forecast(slot,width=128):
 start=time.monotonic()
 mode=CONDITIONS[slot-1]
 assert contract()['axis']==AXIS
 params,fit=coefficients()
 folder=archive()/'release'/mode
 log=folder/'receipt.json';dest=folder/'offers.npz';ordered=folder/'decisions.npz'
 cfg=dict(axis=AXIS,source=LOCK,method=frame(),fit=fit,mode=mode,slot=slot,block=width)
 if log.exists():
  d=load(log)
  assert d['contract']==cfg
  pin(dest,d['offers']);pin(ordered,d['decisions'])
  print('verified',mode,sha(log));return
 (ix,reps,p,s,groups),header=graph(mode)
 anchor=anchor_data(mode,ix)
 gc.collect()
 raw,prior,basis,axis,sources=materialize()
 known=np.ones(20429,bool);known[axis]=False
 assert known.sum()==1593
 library=Comparison(raw,prior,basis,ix,reps,p,s,groups=groups)
 def trace(hi):
  if hi in (width,len(axis))or hi%(width*10)==0:print('ranked',mode,hi,round(time.monotonic()-start,1),flush=True)
 top,stats=score(library,axis,params,width=width,depth=24,trace=trace)
 del library,raw;gc.collect()
 assert all(v.shape==(len(ix),24)for v in top.values())
 save(dest,index=ix,known=known,**top,**{k+'_gates':x for k,x in stats.items()})
 eligible=((p>=0)&(s>.33)).any(1)
 orders,compare=allocate(anchor,known,top,eligible)
 verify={k:dict(base=h,edited=int((orders[k]!=orders[h]).any(1).sum()),
    direct=int(known[orders[h]].sum()))for k,h in compare.items()}
 save(ordered,index=ix,eligible=eligible,**orders)
 text(log,dict(contract=cfg,graph=header,shards=sources,offers=sha(dest),decisions=sha(ordered),
     changed=verify,nominees={k:stamp(x)for k,x in top.items()},ranks={k:stamp(x)for k,x in orders.items()},
     known=stamp(known),seconds=time.monotonic()-start,job=os.environ['PBS_JOBID']))
 print('saved',mode,sha(log),flush=True)
def frame():
 return {k:sha(HERE/k)for k in ('series_paced_apply18.py','series_dispatch18.py','series_paced_fit18.py',
   'series_choice18.py','series_dense_io18.py','series_fields18.py','joint_panel_apply18.py','joint_panel_bank18.py')}
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Require assertions')
 a=argparse.ArgumentParser()
 a.add_argument('--slot',type=int,required=True,choices=range(1,7))
 a.add_argument('--width',type=int,default=128,choices=range(32,161))
 a.add_argument('--graph-only',action='store_true')
 args=a.parse_args()
 if args.graph_only:print(graph(CONDITIONS[args.slot-1],True)[1])
 else:forecast(args.slot,args.width)
