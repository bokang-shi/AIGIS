"""Exact AP decomposition by role count and occupied positions at the same denominator."""
from sensitivity import *
SENSITIVITY='0c4d07d3d9299e5fc39fe40b173333636f73dbde5bcdd6df332b87aa9c2818ec'
SECONDARY='1422bb46822b9f392565e584c0956297d7f349b76cb6b9cb4c3cdd163a0518c6'
def imports():
 j=closed();q=item(pinned(SAVE/'sensitivity.json',SENSITIVITY))
 pinned(HERE/'sensitivity.py',q['script']);insist(q['source']==PARITY)
 b=item(pinned(SAVE/'extended_analysis.json',SECONDARY))
 pinned(HERE/'challenge.py',b['code']);insist(b['lock']==EXT)
 for k,v in b['results'].items():pinned(SAVE/(k+'_extended_metrics.json'),v)
 for name in ('challenge','sensitivity','heads'):
  if name in sys.modules and Path(sys.modules[name].__file__).resolve()==HERE/(name+'.py'):
   sys.modules['placement_'+name]=sys.modules.pop(name)
 return authorize()
def arithmetic(r,m,t,mixed,body,draws,positive):
 mask=m.known[mixed]
 index=np.argsort(~mask,axis=1,kind='stable')
 compact=np.take_along_axis(mixed,index,axis=1)
 same(np.sort(compact),np.sort(mixed))
 actual=r.evaluate(t,mixed,mixed)
 raised=r.evaluate(t,compact,mixed)
 same(raised.active,actual.active);same(raised.weak,actual.weak)
 result=dict(initial=actual.r,compact=raised.r,protected_nonmembers=int((~mask).sum()))
 if positive:
  insist(m.known[body].all())
  use=m.known[compact]
  same(compact[use],body[use])
  direct=r.evaluate(t,body,mixed)
  dp=raised.ap-actual.ap;room=direct.ap-raised.ap;total=direct.ap-actual.ap
  insist(np.abs(dp+room-total).max()<1.e-12)
  insist(min(dp.min(),room.min())>=-1.e-10)
  insist((~actual.active|direct.active).all()and (~actual.weak|direct.weak).all())
  result.update(direct=direct.r,dropped_active=int(direct.active.sum()-actual.active.sum()),dropped_weak=int(direct.weak.sum()-actual.weak.sum()),
       displacement=r.interval(dp,t.query,draws),capacity=r.interval(room,t.query,draws),total=r.interval(total,t.query,draws))
 else:
  insist((raised.ap<=actual.ap+1.e-10).all())
  result.update(lost=r.interval(actual.ap-raised.ap,t.query,draws))
 return result
def main():
 r=imports();m=tables()
 direct=read(SAVE/'direct.npz','original','combined','head','strict_combined','origin')
 allcounts={}
 for tag in CASES:
  b=ingredients(tag,m);orders=retrieve(tag,b);y=r.evidence(r.surface(tag))
  t=r.truthrow(y,y.keep['all']);draws=r.bootstrap(y.group,1825)
  positive=tag=='supported_late'
  insist((m.known[y.t]==positive).all())
  results={}
  if positive:same(direct['origin'],b.origin);same(direct['original'],b.direct)
  with np.load(SAVE/(tag+'_extension.npz'),allow_pickle=False)as f:
   same(b.origin,f['origin'])
   for name in ORDERS:
    candidates={}
    if positive:
     full=m.known[b.orders[name]].all(1)
     hybrid=np.where(full[:,None],direct['head'],direct['original'])
     base={'original':direct['original'],'combined':direct['combined'],'head':direct['head'],
           'whole_head':hybrid,'temporal_open':direct['strict_combined']}
    else:base={'original':None,'head':None,'whole_head':None}
    for key,body in base.items():
     mixed=orders[name][key]if key in ('original','combined')else f[name+'__'+key]
     result=arithmetic(r,m,t,mixed,body,draws,positive)
     candidates[key]=result
     if positive:
      stamp(name,key,'direct',round(result['direct']['map10'],6),'compressed',round(result['compact']['map10'],6),
         'actual',round(result['initial']['map10'],6),'displacement',round(result['displacement']['point'],6),'capacity',round(result['capacity']['point'],6),
         'lost active',result['dropped_active'],'weak',result['dropped_weak'])
     else:stamp(name,key,'unfamiliar actual',round(result['initial']['map10'],6),'compressed',round(result['compact']['map10'],6))
    results[name]=candidates
  allcounts[tag]=dict(identity=r.signature(y),population=t.summary,results=results)
 p=SAVE/'capacity.json'
 write(p,dict(checks=allcounts,source=sha(Path(__file__)),design=sha(HERE/'CAPACITY.md'),sensitivity=SENSITIVITY,extended=SECONDARY))
 stamp('capacity',sha(p))
if __name__=='__main__':main()

