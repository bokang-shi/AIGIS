"""Threshold lock and paired re-evaluation for four already published pairs of files."""
import history_sets20 as h
from pathlib import Path
import os,sys,json,csv,math
sys.path.insert(0,str(h.HERE.parents[1]/'phase19_2026-12-26/crossed'))
import cluster19
from scipy.special import logit,expit
from sklearn.metrics import roc_auc_score,average_precision_score
import pair_threshold19 as old
import numpy as np
PINS={
 'pair_threshold19.py':'d88c5b5bcf780dc5a9eda7126093e3a1c05396b10d5af2e7ea3e4f4e5f2f0755',
 'pair_points19.py':'97a8c483ff88c19bccbff0cac96a6354d8d0a364679a5a518162de7ad2da6a4e',
 'cluster19.py':'058c8a847298cbf82054d90c16d943e4a0a150c5101d7ea1d2b696f7d8994dc6',
 'coldmetric.py':'5c4052b48326985c2f676523211f37f2d4790b492aa823575e4760b0b1aa5c25'}
DEST=h.LOCATION/'review'
POLICIES=['archive','mcc','F05','F1','F2']
SCORES=['auc','ap','precision','recall','mcc']
def validate():
 assert old.D.resolve()==h.A.resolve()
 for folder in (old.HERE,Path(cluster19.__file__).parent):
  for k in PINS:
   if (folder/k).exists():assert h.sha(folder/k)==PINS[k]
 assert h.sha(old.VALID)=='39c224f41edd9ff8420ec94d3d148149e06dd6efffccf5462327238451f7a814'
 assert h.sha(old.OUT/'results.tsv')=='7c44184a3d35dce058698fb4af11fd5d6af58a8732442b2c68117bedf077dde0'
def lock(tag):
 assert tag in h.SIZES
 plan=old.get(old.VALID)['selectors'][tag]
 z,vy,hist,readable,files=old.data(tag)
 assert plan['files']==files and len(vy)==plan['validation']
 curves={};cards={};raw=dict(zip(old.MODELS,hist.T,strict=True))
 for arm in h.ARMS:
  out=[]
  for seed in h.SEEDS:
   p=h.LOCATION/tag/(arm+'_'+str(seed));card=old.get(p/'card.json')
   c=card['plan']
   assert c['arm']==arm and c['seed']==seed and not card['outcomes'] and c['meta']['tag']==tag
   assert c['meta']['source']==h.sha(h.__file__) and c['meta']['protocol']==h.sha(h.HERE/'HISTORY_SETS.md')
   assert c['meta']['files'][tag+'.npz']==files['outputs/cp/'+tag+'.npz']
   assert len(card['train_losses'])==h.EPOCHS and card['drift']<.002
   assert card['weights']==h.sha(p/'model.pt') and card['predictions']==h.sha(p/'forecast.npy')
   cards[p.name]=h.sha(p/'card.json')
   pred=np.load(p/'forecast.npy',allow_pickle=False).astype('d')
   assert pred.shape==(len(hist),)and np.isfinite(pred).all()
   out.append(pred);raw[p.name]=expit(pred)
  s=np.mean(out,0)
  raw[arm]=expit(s)
  raw['with_'+arm]=expit(.5*(s+logit(hist[:,2].clip(1.e-5,1.-1.e-5))))
 # Selection is by validation MCC (original readable mask only for the Komet
 # archived rule). Alternative policies use every validation pair for everyone.
 for key,p in raw.items():
  terms=old.curve(vy,p[:len(vy)])
  points={rule:float(terms['threshold'][terms[rule].argmax()])for rule in POLICIES[1:]}
  points['archive']=points['mcc']
  if key in old.MODELS:
   check=plan['points'][key]
   for method in POLICIES[1:]:assert abs(points[method]-check[method]['threshold'])<1.e-9
   points['archive']=check['archive']['threshold']
  curves[key]=points
 data=np.column_stack(list(raw.values()))
 record=dict(source=h.sha(__file__),tag=tag,predictions=h.sig(data),methods=list(raw),cards=cards,
             selectors=curves,axes=files,thresholds=h.sha(old.VALID),policies=POLICIES,seen_public_labels=False)
 f=DEST/tag/'locked.json'
 old.publish(f,record)
 return z,record,data[len(vy):]
def examine(tag):
 validate();z,locked,x=lock(tag)
 root=DEST/tag
 if (root/'signed.json').exists():
  assert all(h.sha(root/n)==k for n,k in old.get(root/'signed.json').items())
  h.log('REUSE',tag);return
 h.log('LOCKED',tag,h.sha(root/'locked.json'))
 import pair_points19 as p
 y,d,t,ident=p.truth(tag,z);assert len(y)==h.SIZES[tag][2]
 reference={(r['model'],r['rule']):r for r in csv.DictReader((old.OUT/'results.tsv').open(),delimiter='\t')if r['task']==tag}
 names=locked['methods'];m=locked['selectors']
 row=[];compare=[];n=len(y)
 auc=np.array([roc_auc_score(y,s)for s in x.T]);ap=np.array([average_precision_score(y,s)for s in x.T])
 inf=cluster19.influence(y,x)
 assert np.isfinite(inf).all()
 for method in POLICIES:
  thresholds=np.array([m[k][method]for k in names])
  flag=(x>=thresholds).astype('d');mtr=p.measures(flag,y);mtr.update(auc=auc,ap=ap)
  for j,k in enumerate(names):
   rec={name:float(v[j])for name,v in mtr.items()}
   if k in old.MODELS:
    earlier=reference[k,method]
    assert all(abs(float(earlier[w])-rec[w])<1.e-10 for w in SCORES)
   row.append(dict(tag=tag,method=k,rule=method,threshold=thresholds[j],n=n,truth=int(y.sum()),drugs=len(np.unique(d)),proteins=len(np.unique(t)),**rec))
  # Derivatives wrt individual observation weights. Report the two marginal
  # cluster variances as well as their conservative sum for the same change.
  p1=flag.sum(0);truth=y.sum()
  pre=flag*(y[:,None]-mtr['precision'])/p1
  rec=y[:,None]*(flag-mtr['recall'])/truth
  tp=(flag*y[:,None]).mean(0);a=p1/n;b=truth/n
  den=np.sqrt(a*(1.-a)*b*(1.-b))
  assert np.all(den>0)
  numerator=flag*y[:,None]-tp-b*(flag-a)-a*(y[:,None]-b)
  shift=(.5*(1.-2*a)/(a*(1.-a))*(flag-a)+.5*(1.-2*b)/(b*(1.-b))*(y[:,None]-b))
  corr=(numerator/den-shift*mtr['mcc'])/n
  c=np.concatenate((inf,np.stack((pre,rec,corr),2)),2)
  assert np.max(abs(c.sum(0)))<1.e-8
  vals=np.column_stack([mtr[k]for k in SCORES])
  for base in [*old.MODELS,'direct','relation','reassigned','exposure','with_direct','with_relation']:
   k=names.index(base);delta=vals-vals[k]
   a0=cluster19.scatter(d,c-c[:,k:k+1]);a1=cluster19.scatter(t,c-c[:,k:k+1])
   ci=1.96*np.sqrt(a0+a1)
   for j,name in enumerate(names):
    if name==base or name.rsplit('_',1)[-1].isdigit():continue
    for h0,metric in enumerate(SCORES):
     change=delta[j,h0]
     compare.append(dict(tag=tag,rule=method,method=name,base=base,metric=metric,delta=change,lo=change-ci[j,h0],hi=change+ci[j,h0],
            drug_se=math.sqrt(a0[j,h0]),target_se=math.sqrt(a1[j,h0]),changed=int(np.count_nonzero(flag[:,j]!=flag[:,k]))))
 old.table(root/'metrics.tsv',row);old.table(root/'effects.tsv',compare)
 h.note(root/'review.json',dict(locked=h.sha(root/'locked.json'),reviewed_public_file=ident,protocol=h.sha(__file__),historical=PINS))
 h.note(root/'signed.json',{q.name:h.sha(q)for q in root.iterdir()if q.name!='signed.json'})
 h.log('SIGNED',tag,h.sha(root/'signed.json'))
if __name__=='__main__':
 with h.threadpool_limits(1):
  validate()
  for tag in sys.argv[1:]:examine(tag)
