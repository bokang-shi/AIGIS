"""Paired ranking and entry effects against each supplied market order."""
from truth import *
NREP=3000
PAIRS=(('joint','original'),('joint','opportunity'),('joint','static'),('joint','null'),('joint','nuisance_fixed'),
 ('joint','opposite'),('static','opportunity'),('opportunity','original'),('response','original'),
 ('response','shuffled'),('response','wrong_map'),('linear','original'),('raw','original'))
def bootstrap(labels,seed):
 _,g=np.unique(labels,return_inverse=True);g=g.ravel();n=g.max()+1
 check(n<14000)
 r=np.random.default_rng(seed)
 draws=r.multinomial(n,np.full(n,1./n),size=NREP).astype('f')
 return NS(g=g,n=n,weights=draws)
def interval(x,y,w,idx=None):
 group=w.g if idx is None else w.g[idx]
 a=np.bincount(group,weights=x,minlength=w.n)
 b=np.bincount(group,weights=y,minlength=w.n)
 d=w.weights@b;z=(w.weights@a)/d.clip(min=1)
 leave=(a.sum()-a)/(b.sum()-b).clip(min=1)
 m=(b.sum()-b)>0
 if not m.any():return dict(point=float(a.sum()/b.sum()),groups=1)
 return dict(point=float(a.sum()/b.sum()),groups=int((b>0).sum()),low=float(np.quantile(z[d>0],.025)),high=float(np.quantile(z[d>0],.975)),
    leave_low=float(leave[m].min()),leave_high=float(leave[m].max()))
def registered_orders(s,d):
 p=WORK/(s.name+'_orders.npz');r=check_order(s.name)
 check(r['source']==s.proof)
 with np.load(p,allow_pickle=False)as f:
  check(np.array_equal(f['orig'],s.rows)and np.array_equal(f['id'],s.ids)and str(f['axis'])==AX)
  raw={k:f[k]for k in f.files if '__'in k}
 check(len(raw)==r['lists'])
 runs={}
 for name,base in s.p.items():
  for mode in (('order','admit')if name in ARMS else ('pool',)):
   orders={'original':base[:,:10]}
   for arm in ARMS_LOCAL:
    idx=raw[name+'__'+mode+'__'+arm]
    check(idx.shape==(d.n,10)and idx.dtype==np.uint8 and idx.max()<base.shape[1])
    ordered=np.take_along_axis(base,idx,axis=1)
    check((np.diff(np.sort(ordered,axis=1),axis=1)>0).all())
    if mode=='order':check(np.array_equal(np.sort(ordered,axis=1),np.sort(base[:,:10],axis=1)))
    if mode=='admit':check(np.all(np.sum(idx>=10,axis=1)<=1))
    orders[arm]=ordered
   runs[name+'__'+mode]=orders
 return runs
def truthrow(d,mask):
 pos=mask&(d.y==1);weak=mask&(d.y==0);q=d.q;t=d.t
 n=np.bincount(q[pos],minlength=d.n);nvalid=n>0
 support=np.bincount(t[pos],minlength=N);s=np.flatnonzero(support)
 return NS(q=q,t=t,pos=pos,weak=weak,n=n,query=nvalid,s=s,support=support,mask=mask,
   summary=dict(queries=len(np.unique(q[mask])),positive_queries=int(nvalid.sum()),active=int(pos.sum()),weak=int(weak.sum()),targets=len(s)))
def evaluate(t,order,base):
 match=order[t.q]==t.t[:,None]
 h=match.any(1);u=h&t.pos;w=h&t.weak
 i,j=np.nonzero(match&t.pos[:,None])
 flags=np.zeros(order.shape,'i1');flags[t.q[i],j]=1
 nr=(np.cumsum(flags,axis=1)*flags)/np.arange(1.,11.)
 mapped=np.bincount(t.t[i],weights=nr[t.q[i],j]/t.n[t.q[i]],minlength=N)
 ap=nr.sum(1)/t.n.clip(min=1)
 check(abs(mapped.sum()-ap.sum())<1e-7)
 counts=np.bincount(t.t[u],minlength=N)
 source=(order==base)
 changed=(~source.all(1))
 entered=(np.sort(order,axis=1)!=np.sort(base,axis=1)).any(1)
 recovery=(flags.sum(1)/t.n.clip(min=1))
 hit1=flags[:,0].astype('i4')
 r=dict(map10=float(ap[t.query].mean()),active=int(u.sum()),weak=int(w.sum()),
   targets=int((counts>0).sum()),hit1=float(hit1[t.query].mean()),hit10=float(flags[t.query].any(1).mean()),
   recall10=float(recovery[t.query].mean()),macro=float((counts[t.s]/t.support[t.s]).mean()),
   weak_rate=float(w.sum()/max(1,t.weak.sum())),changed=int(changed.sum()),membership=int(entered.sum()),
   exposed=int(np.unique(order).size),positions=digest(order))
 return NS(active=u,weak=w,target=counts,ap=ap,per=mapped,rec=recovery,hit1=hit1,r=r)
def compare(t,a,b,draws):
 d=a.active.astype('i4')-b.active
 e=a.weak.astype('i4')-b.weak
 f=a.ap-b.ap
 gap=a.per-b.per;g=a.target-b.target
 top=int(np.argmax(gap));neg=int(np.argmin(gap))
 u=np.abs(gap)>1.e-8
 leave={}
 # Omit every molecule assayed on the leading favorable protein, including co-assays.
 if gap[top]>1.e-8:
  good=t.query.copy();good[t.q[(t.t==top)&t.mask]]=False
  if good.any():leave=dict(target=top,remaining=int(good.sum()),map_delta=float(f[good].mean()),
      contribution=float(gap[top]/t.query.sum()))
 dif=dict(map=interval(f,t.query,draws[0]),map_blocks=interval(f,t.query,draws[1]),
      active=int(d.sum()),weak=int(e.sum()),gained=int((d>0).sum()),lost=int((d<0).sum()),
      improved=int((f>1.e-10).sum()),worsened=int((f< -1.e-10).sum()),
      positive_targets=int(((gap>0)&u).sum()),negative_targets=int(((gap<0)&u).sum()),leave=leave,
      affected_targets=int((g!=0).sum()),omit_max_count=int(g.sum()-g.max()),
      active_interval=interval(d,t.pos,draws[0],t.q),weak_interval=interval(e,t.weak,draws[0],t.q))
 check(abs(dif['map']['point']-a.r['map10']+b.r['map10'])<1.e-8)
 return dif
def experiment(name):
 s=surface(name);d=evidence(s);runs=registered_orders(s,d)
 draws=bootstrap(d.group,1825),bootstrap(d.target_blocks,90189)
 results={}
 for k,mask in d.keep.items():
  t=truthrow(d,mask)
  out={}
  for job,orders in runs.items():
   metric={arm:evaluate(t,v,orders['original'])for arm,v in orders.items()}
   if job.endswith('__order'):
    for v in metric.values():check(v.r['active']==metric['original'].r['active']and v.r['weak']==metric['original'].r['weak'])
   cmp={a+'_vs_'+b:compare(t,metric[a],metric[b],draws)for a,b in PAIRS}
   out[job]=dict(metrics={k:v.r for k,v in metric.items()},effects=cmp)
   v=metric['joint'].r;b=metric['original'].r
   print(k,job,'baseline',round(b['map10'],6),'joint',round(v['map10'],6),
    'beyond opportunity',round(cmp['joint_vs_opportunity']['map']['point'],6),'active',v['active']-b['active'],'weak',v['weak']-b['weak'])
  results[k]=dict(population=t.summary,evidence=out)
 p=WORK/(name+'_ranking.json')
 room(3*2**20)
 note(p,dict(code=sha(Path(__file__)),truth=sha(HERE_LOCAL/'truth.py'),receipt=signature(d),results=results,
    studies=int(draws[0].n),linked=int(draws[1].n),rounds=NREP))
 log('registered',name,sha(p),'peak',status())
if __name__=='__main__':
 for name in sys.argv[1:]or DATES_LOCAL:experiment(name)

