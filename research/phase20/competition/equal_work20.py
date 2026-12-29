"""Equal screening budgets with paired, re-ranked group sensitivity."""
import history_repeat20 as repeat
from history_repeat20 import a,h
import numpy as np
import pair_points19 as source
from pathlib import Path
import sys,csv

MODELS=['Komet','ConPLex','AIGIS','with_relation','with_direct','with_exposure','with_drug_edges','with_target_edges']
SAMPLES=2048
def cut(x):
 o=np.argsort(-x,kind='stable')
 edge=np.r_[np.flatnonzero(np.diff(x[o])!=0),len(o)-1]
 return o,edge
def hits(engine,weights,truth,fractions):
 o,end=engine
 n=len(o)
 sub=weights[:,o]
 all_mass=np.cumsum(sub,1)[:,end]
 yes=np.cumsum(sub*truth[o],1)[:,end]
 goal=all_mass[:,-1:]*fractions[None,:]
 assert (goal>0).all() and (yes[:,-1]>0).all()
 # Float64 thresholds in sorted group space. Empty groups have zero width.
 tail=np.stack([np.searchsorted(row,b,'left')for row,b in zip(all_mass,goal)])
 rows=np.arange(len(sub))[:,None]
 upper=all_mass[rows,tail];s= yes[rows,tail]
 lower=np.where(tail>0,all_mass[rows,tail-1],0.)
 t=np.where(tail>0,yes[rows,tail-1],0.)
 assert (upper>lower).all() and (tail<len(end)).all()
 win=t+(s-t)*(goal-lower)/(upper-lower)
 rate=win/goal;coverage=win/yes[:,-1:]
 assert np.max(rate)<1.0000001
 return np.stack([rate,coverage,rate*fractions[None,:]*n],2)
def check():
 truth=np.array([1.,0.,0.,1.,1.])
 x=np.array([3.,2.,1.,2.,2.])
 w=np.array([[1.,2.,3.,1.,2.],[0.,2.,0.,2.,0.],[1.,0.,0.,1.,1.]])
 fr=np.array([.2,1/3,.5,.7])
 values=hits(cut(x),w,truth,fr)
 for i,r in enumerate(w):
  ix=np.repeat(np.arange(len(x)),r.astype('i8'))
  for j,b in enumerate(fr):
   n=len(ix)*b
   ordered=np.sort(x[ix])[::-1];k=ordered[int(np.ceil(n)-1)]
   pick=(x[ix]>k);eq=(x[ix]==k);share=(n-pick.sum())/eq.sum()
   keep=pick+eq*share
   assert abs(values[i,j,0]-truth[ix]@keep/n)<1.e-11
 print('TIES_CHECKED')
def draw(tag):
 assert tag in ('protein','drug')
 z,locked,x=a.lock(tag)
 root=a.DEST/tag;sign=a.old.get(root/'signed.json')
 assert all(h.sha(root/k)==v for k,v in sign.items())
 assert locked==a.old.get(root/'locked.json')
 y,d,t,p=source.truth(tag,z)
 assert p==a.old.get(root/'review.json')['reviewed_public_file']
 data={k:x[:,locked['methods'].index(k)]for k in MODELS}
 with (root/'metrics.tsv').open()as f:
  ref={x['method']:x for x in csv.DictReader(f,delimiter='\t')if x['rule']=='archive'}
 n=len(y)
 jobs={'pct_'+str(k):round(k/100.*n)for k in (10,25,40,50,60,75,90)}
 for k in ('Komet','ConPLex'):
  jobs['count_'+k]=int(float(ref[k]['predicted']))
 f=np.array(list(jobs.values()),'d')/n
 engines=[cut(data[k])for k in MODELS]
 def score(w):return np.stack([hits(e,w,y,f)for e in engines],1)
 actual=score(np.ones((1,n)))[0]
 for i,k in enumerate(MODELS):
  for j,b in enumerate(f):
   p=source.budget(data[k],b)
   n0=y@p
   assert abs(n0-actual[i,j,2])<1.e-7
  if k in ('Komet','ConPLex'):
   assert abs(float(ref[k]['tp'])-actual[i,list(jobs).index('count_'+k),2])<1.e-7
 out=root.parent.parent/'equal_work'/tag
 out.mkdir(exist_ok=True,parents=True)
 assert not(out/'signed.json').is_file()
 estimates=[];paired=[]
 for i,k in enumerate(MODELS):
  for j,(task,n1) in enumerate(jobs.items()):
   pr,rec,yes=actual[i,j]
   estimates.append(dict(tag=tag,method=k,budget=task,n=n,positive=int(y.sum()),count=n1,
                    precision=pr,recall=rec,recovered=yes))
 for typ in ('compound','protein','cross'):
  rng=np.random.default_rng(172021)
  draws=[]
  def batch(v):
   keys,ix=np.unique(v,return_inverse=True)
   size=len(keys);b=rng.integers(size,size=(48,size))
   bins=np.bincount((b+(size*np.arange(len(b)))[:,None]).ravel(),minlength=len(b)*size)
   return bins.reshape(len(b),size)[:,ix.ravel()].astype('d')
  for step in range(0,SAMPLES,48):
   mw=batch(d);pw=batch(t)
   w=mw if typ=='compound'else pw if typ=='protein'else mw*pw
   draws.append(score(w[:SAMPLES-step]))
  vals=np.concatenate(draws)
  assert len(vals)==SAMPLES
  for name in ('Komet','ConPLex','AIGIS','with_direct'):
   base=MODELS.index(name);a0=actual-actual[base]
   delta=vals-vals[:,base:base+1]
   interval=np.quantile(delta,[.025,.975],axis=0)
   win=np.mean(delta>0,0)
   for i,k in enumerate(MODELS):
    if i==base:continue
    for j,(task,n1) in enumerate(jobs.items()):
     for l,metric in enumerate(('precision','recall','recovered')):
      paired.append(dict(tag=tag,method=k,base=name,group=typ,budget=task,count=n1,metric=metric,
                         change=a0[i,j,l],lo=interval[0,i,j,l],hi=interval[1,i,j,l],positive=win[i,j,l]))
  print('SCORED',tag,typ,len(vals),flush=True)
 for name,rows in [('estimates',estimates),('paired',paired)]:
  a.old.table(out/(name+'.tsv'),rows)
 h.note(out/'protocol.json',dict(study=h.sha(h.HERE/'BUDGETS.md'),source=h.sha(__file__),
     parent=h.sha(root/'signed.json'),tag=tag,models=MODELS,draws=SAMPLES,n=n,drugs=len(np.unique(d)),
     targets=len(np.unique(t))))
 h.note(out/'signed.json',{f.name:h.sha(f)for f in out.iterdir()if f.name!='signed.json'})
 print('SIGNED',tag,h.sha(out/'signed.json'))
if __name__=='__main__':
 with h.threadpool_limits(1):
  check();a.validate()
  for tag in sys.argv[1:]:draw(tag)
