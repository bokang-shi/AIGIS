"""Pooled Independent Prediction arithmetic. No model training and no library prediction."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fixed'))
import selected_review18 as later
import bench
from paths18 import table,sha,write,read,np
HOME=Path(__file__).resolve().parent
ART=bench.B.parent/'envelope'
R=HOME/'full'
STATS=('map10','hit1','recall10','active','weak')
DRAWS=8192
SEED=8720531
INTEGRATED='integrated__combine'
MAIN='observed__enter'
STABLE='balance__native_new_sign__slots'
LIGHT='balance__native_new_sign__tail'
BASIC='adapt_views'
ORIGINAL='original'
PINS={'late':'aafb697fe0a2f71b6614e8e7b326f57b0e61972bd3ce84e83d39ea9dc977321a','early':'7031f650c3b7027cf1525f7aa43129c20209dc3afb5646713f8feeb45d1c6c8b'}
def digest(order):return hashlib.sha256(np.asarray(order,'<i2',order='C')).hexdigest()
def run():
 assert not bench.ON_CX3
 fp=ART/'orders.npz';lp=later.ARCHIVE
 assert sha(fp)==PINS['early']and sha(lp)==PINS['late']
 for f,s in later.BENCH_HASH.items():assert sha(bench.BANK/f)==s
 p=bench.bank(True);m=bench.N
 early=read(fp);z=read(lp)
 for k in ('q','fold','groups'):np.testing.assert_array_equal(z.pop(k),p[k][:m])
 np.testing.assert_array_equal(z.pop('eligible'),p['ok'])
 assert z.pop('safe').sum()==m-1
 assert len(early)==49 and len(z)==13
 assert np.array_equal(early[ORIGINAL],p['orig'][m:])and np.array_equal(z[BASIC],p['orig'][:m])
 assert not np.intersect1d(p['groups'][:m],p['groups'][m:]).size
 # Cover 30 replacements plus 24 ordering, 40 posterior and 77 intercept policies.
 _,_,_,late=later.sealed()
 for k in later.KEYS:np.testing.assert_array_equal(late[k],z[k])
 src={}
 for receipt,f,n in later.SOURCE:
  path=later.STORE/f
  meta=json.loads((later.REPORT/(receipt+'.json')).read_text('utf8'))
  src[f]=sha(path);assert meta['files'][f]==src[f]
  sub=read(path);assert len(sub)==n
  late.update({receipt+'::'+k:y for k,y in sub.items()})
 assert len(late)==171
 for k,v in z.items():
  if k not in late:late[k]=v
 def assemble(l,e):return np.vstack([late[l],early[e]])
 assert np.array_equal(assemble(BASIC,ORIGINAL),p['orig'])
 summaries=[];folds=[];cost=[];picked=[]
 for k,q in z.items():
  for h in (ORIGINAL,INTEGRATED,'integrated__reorder'):
   if k not in (MAIN,STABLE,LIGHT,BASIC,'all__native_new_sign__tail','observed__balanced','observed__screen','review'):continue
   order=assemble(k,h);name=k+'+'+h
   s=bench.row(p,name,order,scope='pooled');s['sha256']=digest(order)
   summaries.append(s);picked.append((k,h))
   if k in (MAIN,STABLE,LIGHT)and h==INTEGRATED:
    for f in range(4):folds.append(bench.row(p,name,order,scope='fold'+str(f),mask=p['fold']==f))
    for l,e in ((MAIN,ORIGINAL),(MAIN,INTEGRATED),(k,ORIGINAL),('observed__balanced',INTEGRATED)):
     cost.append(bench.row(p,name,order,assemble(l,e),scope='pool',refname=l+'+'+e))
 assert abs(next(r['map10'] for r in summaries if r['name']==BASIC+'+'+ORIGINAL)-.75192544)<1e-8
 assert abs(next(r['map10'] for r in summaries if r['name']==MAIN+'+'+ORIGINAL)-.7577923104863856)<1e-11
 print('summaries',len(summaries),len(late),flush=True)
 # Each benchmark block uses disjoint molecular groups. Compute the joint null over
 # their entire Cartesian product with one random sign per group for every endpoint.
 def block(orders,sl):
  pos=p['n'][sl];ids=np.arange(bench.ALL)[sl]
  group,co=np.unique(p['groups'][sl],return_inverse=True);co=co.ravel()
  def transform(a):
   bench.validate(a,p['ok'])
   y=p['signed'][ids[:,None],a];b=y==1
   ap=(b*b.cumsum(1)/np.arange(1,11)).sum(1)/pos.clip(1)
   return np.column_stack([ap,b[:,0],b.sum(1)/pos.clip(1),b.sum(1),(y<0).sum(1)])
  u=transform(p['orig'][sl]);stack=[]
  for name,order in orders.items():
   delta=transform(order)-u
   q=np.zeros((len(group),5));np.add.at(q,co,delta);stack.append(q)
  return np.stack(stack,1)
 x=block(late,slice(None,m));y=block(early,slice(m,None))
 assert len(x)+len(y)==3679
 norm=np.sqrt((x*x).sum(0)[:,None,:]+(y*y).sum(0)[None,:,:]).clip(1e-10)
 score=np.abs(x.sum(0)[:,None,:]+y.sum(0)[None,:,:])/norm
 ia=[list(late).index(q)for q,h in picked];ib=[list(early).index(h)for q,h in picked]
 goal=score[ia,ib];marg=np.zeros_like(goal);family=marg.copy();metric=marg.copy()
 gen=np.random.default_rng(SEED)
 def draw(w):
  sign=2.*gen.integers(0,2,(64,len(w)),dtype='i1')-1
  return (sign@w.reshape(len(w),-1)).reshape(64,*w.shape[1:])
 for _ in range(DRAWS//64):
  a=draw(x);b=draw(y)
  stat=np.abs(a[:,:,None,:]+b[:,None,:,:])/norm+1e-10
  marg+=(stat[:,ia,ib]>=goal).sum(0)
  q=stat.max((1,2));metric+=(q[:,None,:]>=goal).sum(0)
  family+=(q.max(1)[:,None,None]>=goal).sum(0)
 out=[];scales=np.array([np.count_nonzero(p['n'])]*3+[1,1])
 for i,s in enumerate(summaries):
  for j,k in enumerate(STATS):
   delta=(x[:,ia[i],j].sum()+y[:,ib[i],j].sum())/scales[j]
   assert abs(s[k+'_delta']-delta)<1e-10
   out.append(dict(name=s['name'],metric=k,delta=delta,stat=goal[i,j],raw=(marg[i,j]+1)/(DRAWS+1),
      across_pairs=(metric[i,j]+1)/(DRAWS+1),across_pairs_and_metrics=(family[i,j]+1)/(DRAWS+1)))
 tables={'summary':summaries,'folds':folds,'comparison':cost,'randomization':out}
 for k,v in tables.items():table(R/(k+'.tsv'),v)
 write(R/'release.json',dict(draws=DRAWS,seed=SEED,code=sha(Path(__file__)),panels=PINS,late=src,
        bank=later.BENCH_HASH,early_count=len(early),late_count=len(late),products=len(early)*len(late),
        tests=int(score.size),groups=len(x)+len(y),sources=dict(later=sha(Path(later.__file__)),bench=sha(Path(bench.__file__))),
        tables={f:sha(R/(f+'.tsv'))for f in tables}))
 print('verified',len(out),score.shape)
if __name__=='__main__':run()
