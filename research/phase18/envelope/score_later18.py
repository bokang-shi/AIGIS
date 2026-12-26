"""Frozen transfer to the known 72-slot policy. Evaluation is separate from scoring."""
from bank18 import *
import policy18
import verify18 as ev
import learn18 as tr
bench=ev.bench

def delivery():
 desc=bind('projection_later');blocks=[]
 ix=read(ROOT/'delivery/index.npz')
 for k,h in desc['parts'].items():
  assert sha(stampfile(k))==h
  stampd=bind(k)
  d=read(ROOT/'delivery'/(k+'.npz'))
  assert (ix['fold'][d['q']]==stampd['fold']).all()
  blocks.append(d)
 assert len(blocks)==4
 order=np.argsort(np.concatenate([b['q']for b in blocks]))
 z={k:np.concatenate([b[k]for b in blocks])[order]for k in blocks[0]}
 q=z['q']
 assert np.array_equal(q,ix['q'])and np.array_equal(q,np.flatnonzero(ix['elig'].all(1)&~ix['alert']&~ix['conflict']))
 assert np.unique(q).size==len(q)
 heads={m:{k:z.pop(m+'__'+k)for k in tr.HEADS}for m in tr.MODES}
 return z,heads

def place(x,z,h):
 ids=z['native'];mask=(x[:,:,None]==ids[:,None,:])
 assert np.all(mask.sum(2)<=1)
 present=mask.any(2)
 covered=mask.any(1)
 rank=mask.argmax(1)
 anchor=np.where(covered,-np.log1p(rank),-np.inf)
 gate=policy18.from_log(policy18.logp(h['measure'])+policy18.logp(h['sign']))
 belief=.5*(gate+h['ordered'])
 raw=policy18.raw(z,h)
 def emit(score,replace=False):
  y=x.copy()
  if replace:
   # The strongest five places and any outside-prefix addition remain fixed.
   # Nonmembers are given a worse starting rank than any of the ten.
   available=present&(np.arange(x.shape[1])>=5)
   eligible=~(covered&(rank<5))
   score=np.where(eligible,score,-np.inf)
  else:available=present
  row,col=np.where(available)
  perm=np.argsort(-score,axis=1,kind='stable')
  j=perm[row,available.cumsum(1)[row,col]-1]
  assert np.isfinite(score[row,j]).all()
  y[row,col]=ids[row,j]
  assert (y[~present]==x[~present]).all()
  assert not np.any((np.sort(y,1)[:,:-1]==np.sort(y,1)[:,1:])&(np.sort(y,1)[:,:-1]>=0))
  if not replace:assert np.array_equal(np.sort(y,1),np.sort(x,1))
  return y
 out={}
 for name,effect in dict(joint=.35*belief,report=.35*h['measure'],signed=.5*policy18.logp(h['sign'])).items():
  out['order_'+name]=emit(anchor+effect)
  out['replace_'+name]=emit(np.where(covered,anchor,-np.log(12.))+effect,True)
 out['raw_combine']=raw['combine'];out['raw_original']=raw['original']
 return out

def evaluate():
 if stampfile('later_study').exists():bind('later_study');return
 z,heads=delivery();q=z['q']
 reg,ids=ev.previous.references()
 baseline=reg['observed__enter']
 assert np.array_equal(z['native'],ids[q,:WIDTH])
 pred={}
 for m,h in heads.items():
  prop=place(baseline[q],z,h)
  s=np.array([8,21,890,21,len(q)-3])
  test=place(baseline[q[s]],{k:v[s]for k,v in z.items()},{k:v[s]for k,v in h.items()})
  for name,v in prop.items():
   assert np.array_equal(test[name],v[s])
   if name=='raw_original':
    if name in pred:
     assert np.array_equal(pred[name][q],v)
     continue
    key=name
   else:key=m+'__'+name
   new=baseline.copy();new[q]=v;pred[key]=new
 stamp('frozen',len(pred),len(q))
 # Access the later outcomes only after all proposals are fixed.
 a=bench.bank()
 both=bench.bank(True);old=bench.pooled_later(both,baseline)
 assert abs(bench.metrics(both,old)['map10'][both['n']>0].mean()-.7577923104863856)<1.e-12
 z['groups']=a['groups'][q];z['clean']=np.ones(len(q),bool)
 assert not np.intersect1d(z['groups'],both['groups'][OFFSET:]).size
 role=ev.head_tests(tr.targets(a['signed'][q],z['native']),z,heads)
 stamp('head_tests',len(role))
 rows=[];paired=[];strata=[]
 for key,x in pred.items():
  rows.append(bench.row(a,key,x,baseline,'later',refname='observed'))
  rows.append(bench.row(both,key,bench.pooled_later(both,x),old,'pooled',refname='observed'))
  if '__'not in key:continue
  m,name=key.split('__')
  for comp in ev.refs(m):
   if comp==m:continue
   alt=comp+'__'+name
   paired.append(bench.row(a,key,x,pred[alt],'later',refname=alt))
  if m=='integrated':
   for f in range(4):
    strata.append(bench.row(a,key,x,baseline,'fold'+str(f),mask=a['fold']==f,refname='observed'))
 o=ROOT/'delivery/orders.npz';compressed(o,**pred)
 files=[o]
 for k,t in (('metrics',rows),('comparison',paired),('roles',role),('subgroups',strata)):
  p=ROOT/'transfer'/(k+'.tsv');table(p,t);files.append(p)
 archive('later_study',files,code=sha(Path(__file__)),protocol=sha(HERE/'TRANSFER.md'),carrier=sha(stampfile('projection_later')),
  sources=dict(ev.previous.OLD),training=sha(stampfile('study')),outcomes=sha(bench.BANK/'bank_later.npz'),retained=OFFSET-len(q))
if __name__=='__main__':evaluate()
