"""Evaluate only registered placements, paired by publication and molecule."""
from reconstruct import *
LOCK='946dec75f42eb4db900c5a6fec22e429d214d48c09f651ebf8c36404d76ddaef'
PREVIOUS='384ee80f34c0e3ad694e80ffea9550d294b146a55b12a3f3583c122487b4e7fd'
def authorize():
 lock=item(pinned(SAVE/'frozen.json',LOCK))
 insist(validate()==lock['api']);pinned(HERE/'reconstruct.py',lock['code'])
 for name in CASES:pinned(SAVE/(name+'_controls.npz'),lock['sets'][name]['digest'])
 release=item(pinned(A/'registry/assay_local/DELIVERY.json',PREVIOUS))
 for path,info in release['files'].items():
  if path.startswith('code/')and path.endswith('.py'):pinned(HERE.parent/path[5:],info['sha256'])
 insist(os.environ.get('AIGIS_X18_SCOPE')=='publication')
 sys.path.insert(0,str(HERE.parent/'assay_local'))
 import ranking as r
 insist(r.AX==AX and r.MARKET==SHA['market'])
 return r
def retrieve(name,d):
 f=read(SAVE/(name+'_service.npz'),'origin','index',*ORDERS)
 same(f['origin'],d.origin);same(f['index'],d.rows)
 cohorts={}
 with np.load(SAVE/(name+'_controls.npz'),allow_pickle=False)as z:
  same(z['origin'],d.origin);same(z['index'],d.rows)
  for k in ORDERS:
   sets={'original':d.orders[k],'combined':f[k]}
   sets.update({key.split('__',1)[1]:z[key]for key in z.files if key.startswith(k+'__')and not key.endswith('__swaps')})
   cohorts[k]=sets
 return cohorts
def event_coverage(t,d,m,k,v):
 full=d.orders[k];p=t.pos;weak=t.weak
 h0=(full[t.q]==t.t[:,None]).any(1)
 h1=(v[t.q]==t.t[:,None]).any(1)
 side=d.forecast['supplement'];overlap=(side[t.q]==t.t[:,None]).any(1)
 padding=(d.direct[t.q]==t.t[:,None]).any(1)&~h0
 allowed=m.compatible[t.t]
 out={}
 for key,kind in [('active',p),('weak',weak)]:
  observed=kind&allowed
  added=kind&h1&~h0
  removed=kind&h0&~h1
  missed=observed&~h0
  insist((~added|padding|overlap).all()and (~(added|removed)|allowed).all())
  out[key]=dict(registered=int(kind.sum()),eligible=int(observed.sum()),missed=int(missed.sum()),
          possible=int(((overlap|padding)&missed).sum()),offered=int((overlap&missed).sum()),
          from_temporal_only=int((added&overlap&~padding).sum()),from_underlying_only=int((added&padding&~overlap).sum()),
          joint=int((added&padding&overlap).sum()),lost=int(removed.sum()),new=int(added.sum()),
          available_original=int((observed&h0).sum()),available_final=int((observed&h1).sum()))
 return out
def contribution(r,t,metrics,w):
 b,order,admit,both=[metrics[m].ap for m in ('original','projected','admission','combined')]
 rank=.5*(order-b+both-admit)
 include=.5*(admit-b+both-order)
 insist(np.max(np.abs(rank+include-both+b))<1.e-9)
 return dict(nomination=r.interval(include,t.query,w[0]),ordering=r.interval(rank,t.query,w[0]),
       interaction=r.interval(both-order-admit+b,t.query,w[0]))
def observed(r,t,bank,draws):
 original=bank['original'];metrics={k:r.evaluate(t,v,original)for k,v in bank.items()}
 out={k:q.r for k,q in metrics.items()}
 for tag,order in bank.items():
  i=(order[t.q]==t.t[:,None]).any(1)
  weak1=int((t.weak&(order[t.q,0]==t.t)).sum())
  out[tag].update(weak1=weak1,weak_only=int((np.bincount(t.q[t.weak&i],minlength=len(original))>0)[~t.query].sum()))
 effects={}
 for k,x in metrics.items():
  if k!='original':effects[k+'_vs_original']=r.compare(t,x,metrics['original'],draws)
  if k not in ('original','combined')and 'combined'in bank:effects['combined_vs_'+k]=r.compare(t,metrics['combined'],x,draws)
 tax=contribution(r,t,metrics,draws)if 'admission'in bank else None
 return dict(metrics=out,effects=effects,decomposition=tax),metrics
def slices(t,stats,slots):
 b=stats['original'];a=stats['combined'];out={}
 for name,take in [('single',t.n==1),('multiple',t.n>1),('all_supported',slots==10),('mixed',slots<10),('few_supported',slots<=4)]:
  valid=take&t.query
  if not valid.any():continue
  out[name]=dict(n=int(take.sum()),active_n=int(valid.sum()),initial=float(b.ap[valid].mean()),final=float(a.ap[valid].mean()),
      active=int(a.active[take[t.q]].sum())-int(b.active[take[t.q]].sum()),
      weak=int(a.weak[take[t.q]].sum())-int(b.weak[take[t.q]].sum()))
 return out
def process(r,m,name):
 d=ingredients(name,m);v=retrieve(name,d)
 s=r.surface(name);same(s.ids,d.origin)
 y=r.evidence(s);t=r.truthrow(y,y.keep['all'])
 role=m.known[t.t];insist((role==(name=='supported_late')).all())
 draws=r.bootstrap(y.group,1825),r.bootstrap(y.target_blocks,90189)
 orig=item(A/'registry/assay_local'/(name+'_ranking.json'))['results']['all']
 same_pop=(t.summary==orig['population']);insist(same_pop)
 report={}
 for k,z in v.items():
  same(s.p[k][:,:10],d.orders[k])
  data,metrics=observed(r,t,z,draws)
  b=metrics['original'].r;new=metrics['combined'].r
  for prop in ('map10','active','weak','hit1','recall10','hit10'):insist(b[prop]==orig['evidence'][k+'__order']['metrics']['original'][prop],prop)
  if name=='offaxis':
   for candidate in metrics.values():
    same(candidate.ap,metrics['original'].ap);same(candidate.active,metrics['original'].active);same(candidate.weak,metrics['original'].weak)
  data.update(sources=event_coverage(t,d,m,k,z['combined']),subsets=slices(t,metrics,m.known[d.orders[k]].sum(1)))
  report[k]=data
  g=data['effects']['combined_vs_original']
  stamp(name,k,'MAP',round(b['map10'],7),round(new['map10'],7),'delta',g['map'],'A',new['active'],g['active'],'W',new['weak'],g['weak'])
  stamp('controls',[(u,round(q.r['map10'],6),q.r['active'],q.r['weak'])for u,q in metrics.items()if u not in ('original','combined')])
  stamp('nomination',data['decomposition']['nomination']['point'],'ordering',data['decomposition']['ordering']['point'])
 refs={}
 for name0,v0 in d.reference.items():
  z,_=observed(r,t,dict(original=d.facts[name0],combined=v0),draws)
  refs[name0]=z
  stamp('reference',name0,[(a,round(b['map10'],7))for a,b in z['metrics'].items()])
 return dict(evidence=r.signature(y),population=t.summary,draws=r.NREP,papers=int(draws[0].n),linked=int(draws[1].n),
      historical=refs,portfolios=report)
def main():
 r=authorize();m=tables();summary={}
 for name in CASES:
  result=process(r,m,name)
  p=SAVE/(name+'_effects.json')
  write(p,result)
  summary[name]=sha(p)
 p=SAVE/'analysis.json'
 write(p,dict(results=summary,code=sha(Path(__file__)),lock=LOCK,previous=PREVIOUS))
 stamp('checked effects',sha(p))
if __name__=='__main__':main()

