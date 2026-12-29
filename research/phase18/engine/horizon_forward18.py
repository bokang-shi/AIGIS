"""Prospective-style 2022–23 check of rankings learnt through 2021.

No late-panel outcome is opened. Cross-molecule controls are destructive
tests of specificity, never Independent Prediction routes.
"""
from horizon_run18 import *
from time_evaluate18 import load_estimate
from scipy.special import expit
from scipy.stats import rankdata
def closed_prior(g):
 e,r,ep=load_estimate(g.date,'event')
 a,s,ap=load_estimate(g.date,'active')
 assert np.array_equal(e['risk'],g.risk)and np.array_equal(a['risk'],g.risk)
 k='closed_combined';p=.6*e[k][g.risk]+.4*a[k][g.risk]
 return torch.as_tensor((p-p.mean()).astype('f'),device=g.dev),[ep,ap]
def choose(x,k):
 # An accession order tie-breaker applies before, not after, truncation.
 # When the boundary is unique, sorting just the best k is sufficient.
 p,v=torch.topk(x,k+1,dim=1,sorted=True)
 collide=p[:,k]==p[:,k-1]
 ix=v[:,:k].sort(1).values
 ii=x.gather(1,ix).argsort(dim=1,descending=True,stable=True)
 idx=ix.gather(1,ii)
 if collide.any():idx[collide]=x[collide].argsort(dim=1,descending=True,stable=True)[:,:k]
 return idx
def forecast(net,g,data,loc,state):
 q,s,u=net(g,*unpack(data,loc),state=state)
 return q,s,u
def recipes(q,s,u,c):
 active=q+torch.nn.functional.logsigmoid(s)
 combined=active-.60*u+.66*c
 yield 'reported',q
 yield 'active',active
 yield 'conditioned',combined
 yield 'conditional',active-u
 yield 'emphasis',active-.20*u+.38*c
def verify_query(net,g,data,state):
 take=torch.tensor([3,5,4,3,0,len(data['ids'])-1],device=g.dev)
 a=forecast(net,g,data,take,state)
 perm=torch.tensor([5,2,4,1,0,3,1,2],device=g.dev)
 b=forecast(net,g,data,take[perm],state)
 drift=0.
 for v,w in zip(a,b):
  err=(v[perm]-w).abs().max().item()
  assert err<1.e-3,err
  drift=max(drift,err)
  assert torch.equal(choose(v,10)[perm],choose(w,10)),('leader drift',err)
 return drift
def evaluate(g,data,forecast):
 rec=data['rec'].cpu().numpy();sign=data['sign'].cpu().numpy()
 i,j=np.where(rec>=0);t=rec[i,j];y=sign[i,j]
 n=len(rec);labels=np.bincount(i[y==1],minlength=n)
 den=np.bincount(t[y==1],minlength=len(g.target))
 rng=np.random.default_rng(714913)
 permutations=np.vstack([rng.permutation(n)for _ in range(15)])
 proper=(den>0);active=y==1;weak=y==0
 result=[]
 for method,(top,logpr) in forecast.items():
  order=np.asarray(top);assert (np.diff(np.sort(order,axis=1),axis=1)>0).all()
  hits=order[i]==t[:,None]
  rank=np.where(hits.any(1),hits.argmax(1)+1,999999)
  true=(rank<=10)&active;pick=(rank<=10)&weak
  score=np.zeros((n,10),'f');score[i[true],rank[true]-1]=1.
  precision=score.cumsum(1)/np.arange(1,11)[None]
  ap=(precision*score).sum(1)/labels.clip(1,10)
  recovered=np.bincount(t[true],minlength=len(den))
  macro=np.mean(recovered[proper]/den[proper])
  rotate=[];pool=[];chance=[]
  for perm in permutations:
   k=order[perm[i]]==t[:,None]
   rotate.append((k[:,:10].any(1)&active).sum())
   pool.append((k.any(1)&active).sum());chance.append((k[:,:10].any(1)&weak).sum())
  vals=dict(method=method,molecules=n,positive=int((labels>0).sum()),actives=int(active.sum()),weak=int(weak.sum()),targets=int(proper.sum()),
     map10=ap[labels>0].mean(),hit1=np.mean(score[labels>0,0]),recall10=np.mean(score.sum(1)[labels>0]/labels[labels>0]),
     macro=macro,active10=int(true.sum()),weak10=int(pick.sum()),distinct10=int((recovered>0).sum()),
     active184=int(((rank<=184)&active).sum()),weak184=int(((rank<=184)&weak).sum()),
     distinct184=len(np.unique(t[(rank<=184)&active])),shift10=np.mean(rotate),shift_weak10=np.mean(chance),shift184=np.mean(pool),
     loss_active=-np.mean(logpr[i[active],j[active]]),loss_all=-np.mean(logpr[i,j]))
  result.append(vals)
 return result
def tablefile(p,rows):
 h=tmp(p)
 with h.open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
  w.writeheader();w.writerows(rows)
 h.replace(p)
@torch.inference_mode()
def check(g,data,index,prior,truth,mode,seed,e):
 cfg=options(g.date,mode,seed)
 key=label(g.date,mode,seed)+'_'+str(e)
 tag='horizon_forward_'+key
 if (J/(tag+'.json')).exists():verified(tag);return
 net,m=trained(cfg,e,g.dev);state=net.state(g)
 drift=verify_query(net,g,data,state)
 heads={};values={}
 for i in range(0,len(index),128):
  sl=slice(i,i+128)
  q,s,u=forecast(net,g,data,sl,state)
  for k,x in list(recipes(q,s,u,prior))+[('closed',prior[None].expand_as(q)),('marginal',u)]:
   assert torch.isfinite(x).all()
   cand=choose(x,184)
   v=x.log_softmax(1).gather(1,data['rec'][sl].clip(min=0))
   heads.setdefault(k,[]).append(cand.short().cpu().numpy())
   values.setdefault(k,[]).append(v.cpu().numpy())
 batch={k:(np.concatenate(pred),np.concatenate(values[k]))for k,pred in heads.items()}
 rows=evaluate(g,data,batch)
 summary=[dict(mode=mode,seed=seed,epoch=e,**r)for r in rows]
 dst=F/'horizon/forward'/(key+'.tsv');tablefile(dst,summary)
 # Keep validation ranks for paired receptor and study attribution.
 f=O/'horizon/forward'/(key+'.npz');p=tmp(f)
 with p.open('wb')as fi:
  np.savez_compressed(fi,origin=index,**{k:g.target.cpu().numpy()[v[0]].astype('i2')for k,v in batch.items()if k not in ('closed','marginal')})
 p.replace(f)
 done(tag,[f,dst],training=m,source=sha(Path(__file__)),prior=truth,replay=drift,dev=True)
 stamp(mode,e,*[(v['method'],v['active10'],v['distinct10'],v['active184'],round(float(v['shift10']),1))for v in rows if v['method']in ('active','conditioned','closed')])
def main():
 p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',choices=KINDS,default=list(KINDS))
 p.add_argument('--seed',type=int,default=DEFAULT)
 a=p.parse_args();setup();assert LOCAL
 g=build(BASELINE);data,ix,ids=queries(g)
 prior,truth=closed_prior(g)
 for k in a.modes:
  for e in options(BASELINE,k,a.seed)['save']:check(g,data,ids,prior,truth,k,a.seed,e)
if __name__=='__main__':main()
