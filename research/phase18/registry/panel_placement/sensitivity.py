"""Direct comparator, position attribution, target concentration and conditional sign utility."""
from match_all import *
from effects import observed,event_coverage
from reconstruct import membership
PARITY='a8156426f212701ce7e19372f7c46770319df7c52c052df5885193a7775ad507'
def closed():
 prior=item(pinned(SAVE/'match_all.json',PARITY))
 insist(prior['inputs']==proof())
 pinned(SAVE/'direct.npz',prior['direct']['data'])
 return prior
def dispersion(r,t,y,a,b,draws):
 # Differences in active and weak recovery have different totals but the same document draw.
 w=draws[0]
 def vectors(q,total,events):
  denominator=np.bincount(w.g[q],weights=total,minlength=w.n)
  numerator=np.bincount(w.g[q],weights=events,minlength=w.n)
  z=w.weights@denominator
  insist((z>0).all())
  return (w.weights@numerator)/z,float(numerator.sum()/denominator.sum())
 aa,act=vectors(t.q,t.pos,a.active.astype('i4')-b.active)
 ww,weak=vectors(t.q,t.weak,a.weak.astype('i4')-b.weak)
 contrast=aa-ww
 interval=dict(point=act-weak,low=float(np.quantile(contrast,.025)),high=float(np.quantile(contrast,.975)))
 da=a.ap-b.ap
 pt=a.per-b.per;ct=a.target-b.target
 before=t.support[t.s];tg=ct[t.s]/before
 macro=r.interval(tg,np.ones(len(t.s)),r.bootstrap(t.s,192671))
 skip={}
 for label,v in [('ap',pt),('net',ct)]:
  order=np.argsort(-v,kind='stable')
  for size in (1,3,5):
   exclude=order[:size]
   mask=~np.isin(t.t,exclude)
   keep=t.query&~(np.bincount(t.q[~mask],minlength=len(t.query))>0)
   key=label+'_'+str(size)
   score=r.interval(da*keep,keep,w)
   skip[key]=dict(delta=score,n=int(keep.sum()),omit=exclude.tolist(),
          active=int(a.active[keep[t.q]].sum())-int(b.active[keep[t.q]].sum()),
          weak=int(a.weak[keep[t.q]].sum())-int(b.weak[keep[t.q]].sum()))
 m=(np.abs(pt)>1e-10)|(ct!=0)
 names=read(pinned(A/'registry/full/axis.npz'),'acc')['acc']
 effects={str(names[k]):dict(index=int(k),known=int(t.support[k]),before=int(b.target[k]),after=int(a.target[k]),
     map=float(pt[k]/t.query.sum()))for k in np.flatnonzero(m)}
 return dict(active_minus_weak=interval,macro_recall=macro,remove=skip,targets=effects)
def signal(task,bank):
 observed={k:task.slate(v)for k,v in bank.items()}
 effect={k:task.delta(val[0],observed['original'][0])for k,val in observed.items()if k!='original'}
 return dict(eligibility=task.summary,values={k:v[1]for k,v in observed.items()},effects=effect)
def promoted(v,m,abstain,winner):
 base=v['original'];z={'original':base}
 for k,order in v.items():
  if k not in ('combined','direct','reversed','placebo','projected'):continue
  y=helper._head(base,order,m.compatible)
  z[k]=np.where(abstain[:,None],base,y)
 z['admission']=membership(base,z['combined'])
 same(winner,z['combined'])
 same(np.sort(z['projected']),np.sort(base))
 hold=(~m.compatible[base])|abstain[:,None]
 for y in z.values():valid(y);same(y[hold],base[hold]);same(y[:,0],base[:,0])
 return z
def main():
 j=closed()
 # hpa.forward_audit also has a sibling challenge.py. Its relative import needs its own module.
 if 'challenge'in sys.modules and Path(sys.modules['challenge'].__file__).resolve()==HERE/'challenge.py':
  sys.modules['placement_challenge']=sys.modules.pop('challenge')
 r=authorize();m=tables()
 tag='supported_late'
 b=material(m,tag);y=r.evidence(r.surface(tag))
 same(b.origin,read(SAVE/'direct.npz','origin')['origin'])
 t=r.truthrow(y,y.keep['all']);draws=r.bootstrap(y.group,1825),r.bootstrap(y.target_blocks,90189)
 import discrimination
 task=discrimination.same(y,y.keep['all'])
 direct=read(SAVE/'direct.npz',*j['direct']['cases'])
 stamp('eligible',task.summary)
 experiment=retrieve(tag,b)
 analysis={'direct':direct}
 analysis['direct_head']=promoted(direct,m,np.zeros(len(b.direct),bool),direct['head'])
 extra=read(SAVE/(tag+'_extension.npz'),*[(ORDERS[k]+'__'+rule)for k,rule in enumerate(('whole_head','head'))])
 for k,name in enumerate(ORDERS):
  abstain=~m.known[b.orders[name]].all(1)if not k else np.zeros(len(b.direct),bool)
  decision='head'if k else'whole_head'
  analysis[name]=promoted(experiment[name],m,abstain,extra[name+'__'+decision])
 result={}
 for label,bank in analysis.items():
  score,stats=observed(r,t,bank,draws)
  score['sign']=signal(task,bank)
  a=stats['combined'];start=stats['original']
  score['sensitivity']=dispersion(r,t,y,a,start,draws)
  if label in ORDERS:
   score['entries']=event_coverage(t,b,m,label,bank['combined'])
   active=y.keep['all']&m.known[b.orders[label]].all(1)[t.q]
   if active.any():
    sub=discrimination.same(y,active)
    score['all_supported_cells']=signal(sub,bank)
  result[label]=score
  stamp(label,[(k,round(g.r['map10'],6),g.r['active'],g.r['weak'],round(score['sign']['values'][k]['equal_cell'],6))
       for k,g in stats.items()])
  stamp('dispersion',score['sensitivity']['active_minus_weak'],score['sensitivity']['macro_recall'])
 p=SAVE/'sensitivity.json'
 write(p,dict(source=PARITY,script=sha(Path(__file__)),evidence=r.signature(y),results=result))
 stamp('checked',sha(p))
if __name__=='__main__':main()

