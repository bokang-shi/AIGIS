"""Release custody, retrospective controls and prediction-only field access."""
from joint_broad_input18 import DEST,sha,load,H,ROOT,T,save,dump,read,PANELS,resolution,signed,GUARD,AXIS,PUBLIC,SEED,both
from joint_broad_worker18 import MODES,verify
from joint_broad_service18 import FIELDS,BASES,rarity,pack,search,rerank
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import gc,sys,time
EXTERNAL=ROOT/'remote/publication/results/broad_joint'
PROFILE=PUBLIC/'spatial/historical.npz'
def materials(path=DEST):
 proof=load(path/'input.json')
 assert proof['guard']==GUARD and proof['axis']==AXIS
 for k,v in proof['files'].items():assert sha(path/k)==v
 for k,v in proof['scripts'].items():assert sha(H/k)==v
 d=read(path/'chemistry.npz','bits','info','index','eligible')
 rows=read(path/'registration.npz','origin','location','first','sources','strict','novel','new_scaffold','unseen_source','cluster','direct_reps','prior_reps')
 known,prior=rarity(PROFILE)
 alt={k:[]for k in FIELDS}
 for i,name in enumerate(PANELS):
  path0,c,files=resolution(name)
  assert sha(path0/'screen.json')==proof['authority'][name]
  local=rows['location'][rows['sources']==i]
  arr=read(path0/'orders.npz','origin','sure','minimal_first','shield','empirical_first','screen_explicit')
  spare=signed('offer_orders/'+name+'/full_specific_rescue_2_paired.npz',files,'sparing')
  np.testing.assert_array_equal(spare['origin'],arr['origin'])
  np.testing.assert_array_equal(arr['origin'][local],rows['origin'][rows['sources']==i])
  out=arr['sure'].copy()
  q,t=np.nonzero(known[out]);out[q,t]=spare['sparing'][q,known[out].cumsum(1)[q,t]-1]
  for k,m in zip(FIELDS,('sure','minimal_first','shield','empirical_first','screen_explicit','spare')):
   alt[k].append((out if m=='spare'else arr[m])[local])
  del out,arr,spare
 fields={k:np.concatenate(v).astype('i4')for k,v in alt.items()}
 return SimpleNamespace(**rows,authority=proof,chem=d,fields=fields,
    query=pack(fields,known),known=known,prior=prior)
def remote(a,location=EXTERNAL):
 card=load(location/'peers.json');data=location/'peers.npz'
 assert card['job']!='local'and card['source']==a.authority['files']['chemistry.npz']
 for k,v in card['files'].items():assert v==a.authority['scripts'][k]
 assert sha(data)==card['expected']and data.stat().st_size==card['size']
 d=read(data,'ids','scores','methods')
 assert list(d['methods'])==list(MODES)
 verify(a.chem,d['ids'],d['scores'],count=23)
 for j,k in enumerate(MODES):
  idx=d['ids'][:,j];q,t=np.nonzero(idx>=0)
  v=idx[q,t]
  assert not np.any(np.diff(np.sort(idx,axis=1),axis=1)==0)or ((np.diff(np.sort(idx,axis=1),axis=1)==0)&(np.sort(idx,axis=1)[:,:-1]>=0)).sum()==0
  assert not (q==v).any()
  if k=='forward':
   assert a.novel[q].all()and(a.first[q]==2025).all()and(a.first[v]==2024).all()
   assert np.isin(v,a.prior_reps).all()
  else:
   assert not(a.cluster[q]==a.cluster[v]).any()
   assert np.isin(v,a.direct_reps).all()
   if k=='source':assert (a.sources[q]==a.sources[v]).all()
   if k=='opposite':assert (a.sources[q]!=a.sources[v]).all()
   if k=='disjoint':assert (a.chem['info'][q,2]!=a.chem['info'][v,2]).all()
   if k in MODES[3:7]:assert (a.chem['info'][q,j]==a.chem['info'][v,j]).all()
 a.peers=d['ids'];a.weights=d['scores'];a.receipt=card
 return a
def control(a,mode):
 # Keep the exact query-specific similarity spectrum and distinct-peer count.
 # Replace identities with uniformly sampled independent representatives.
 # Shuffle within the designated source cohort for the matched source control.
 j=MODES.index(mode)
 src=a.peers[:,j];score=a.weights[:,j]
 rng=np.random.default_rng(SEED+31*j)
 out=np.full(src.shape,-1,'i4')
 for cohort in (0,1):
  q=np.flatnonzero(a.sources==cohort)
  if mode=='forward':
   q=q[a.novel[q]];donors=a.prior_reps
  elif mode=='source':
   donors=a.direct_reps[a.sources[a.direct_reps]==cohort]
  else:donors=a.direct_reps
  assert len(donors)>300
  choice=rng.integers(len(donors),size=(len(q),src.shape[1]))
  for k in range(src.shape[1]):
   while True:
    hit=(choice[:,:k]==choice[:,k:k+1]).any(1)
    if mode!='forward':hit|=a.cluster[donors[choice[:,k]]]==a.cluster[q]
    if not hit.any():break
    choice[hit,k]=rng.integers(len(donors),size=int(hit.sum()))
  out[q]=np.where(src[q]<0,-1,donors[choice])
 np.testing.assert_array_equal(out<0,src<0)
 return out,score
def libraries(a,kind):
 if kind.endswith('_random'):return control(a,kind[:-7])
 j=MODES.index(kind)
 return a.peers[:,j],a.weights[:,j]
def pilot():
 a=materials();p=both();n=2651
 rng=np.random.default_rng(SEED)
 ix=np.r_[np.arange(n),rng.choice(np.flatnonzero(a.sources==1),n,replace=False)]
 inputs=dict(fp=p.five[ix],raw=p.raw[ix],neutral=p.neutral[ix])
 start=time.monotonic()
 ids,weights=search(**inputs)
 print('exact search',len(ix),round(time.monotonic()-start,2),flush=True)
 from joint_broad_service18 import STRATEGIES
 sets={'index':ix,'ids':ids,'weights':weights}
 q=a.query[ix]
 for baseline in BASES:
  start=time.monotonic()
  outputs,detail=rerank(q,q,ids,weights,a.known,baseline=baseline,strategies=STRATEGIES,prior=a.prior,explain=True)
  print(baseline,round(time.monotonic()-start,2),[(k,int((v!=q[:,FIELDS.index(baseline)]).sum()))for k,v in outputs.items()],flush=True)
  sets.update({baseline+'__'+k:v for k,v in outputs.items()})
 save(DEST/'pilot.npz',**sets)
if __name__=='__main__':pilot()
