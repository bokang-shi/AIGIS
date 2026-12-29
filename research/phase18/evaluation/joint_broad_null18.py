"""Blind library controls preserving graph topology, years and source composition.

Rewire voting chemistry globally within strata. Every edge retains its true
weight, shared neighbours stay shared, and no donor can vote for an alias.
No appraisal labels or report outcomes are read. These nulls are diagnostic
controls, never input to the library API.
"""
from joint_broad_forecast18 import *
import time
REPEATS=12
BEGIN=2701141
PLACEBO=DEST/'nulls'
def permutation(a,mode,seed):
 j=MODES.index(mode);old=a.peers[:,j];scores=a.weights[:,j]
 index=a.prior_reps if mode=='forward'else a.direct_reps
 stable=a.sources[index]*2+(a.first[index]-2024)
 lookup=np.full(len(a.sources),-1,'i4');lookup[index]=np.arange(len(index))
 active=(scores>CHEM)&(old>=0)
 q,r=np.nonzero(active)
 src=old[q,r];rows=lookup[src]
 assert (rows>=0).all()
 vals=np.arange(len(index))
 rng=np.random.default_rng(seed)
 for label in np.unique(stable):
  group=np.flatnonzero(stable==label)
  assert len(group)>128
  vals[group]=rng.permutation(group)
 # Design constraints involve only assignment and alias groups. A forward
 # query was already vetted against all previous raw and neutral identities.
 if mode=='mixed':
  linear=a.cluster[q].astype('i8')*len(index)+rows
  banned=set(linear.tolist())
  def conflicts(r,c):return int(a.cluster[index[c]])*len(index)+int(r) in banned
  def fault():
   same=a.cluster[index[vals[rows]]]==a.cluster[q]
   return np.union1d(np.unique(rows[same]),np.flatnonzero(vals==np.arange(len(index))))
 else:
  assert mode=='forward'and (a.first[src]==2024).all()and a.novel[q].all()
  def conflicts(r,c):return False
  def fault():return np.flatnonzero(vals==np.arange(len(index)))
 trial=fault()
 for i in trial:
  pool=np.flatnonzero(stable==stable[i]);swapped=False
  for z in rng.permutation(pool):
   if z==i or z==vals[i] or i==vals[z]:continue
   if conflicts(i,vals[z])or conflicts(z,vals[i]):continue
   vals[z],vals[i]=vals[i],vals[z]
   swapped=True;break
  assert swapped
 assert len(fault())==0 and (stable[vals]==stable).all() and np.array_equal(np.sort(vals),np.arange(len(index)))
 # Remove non-voting edges. Their weights were identically zero.
 dest=np.full_like(old,-1)
 dest[q,r]=index[vals[rows]]
 assert (dest[q,r]!=src).all()
 assert np.array_equal(a.sources[src],a.sources[dest[q,r]])
 assert np.array_equal(a.first[src],a.first[dest[q,r]])
 assert np.array_equal(active.sum(1),(dest>=0).sum(1))
 return dest,np.where(active,scores,0.),dict(seed=seed,links=len(q),mapping=hashlib.sha256(vals.astype('<i4').tobytes()).hexdigest())
def predict(a,mode,j):
 dest,weights,receipt=permutation(a,mode,BEGIN+100*MODES.index(mode)+j)
 comp={'sure_dual_agree':a.fields[BASES[0]].astype('i2'),'early_dual':a.fields[BASES[1]].astype('i2')}
 active=np.flatnonzero((dest>=0).any(1))
 for i in range(0,len(active),256):
  ids=active[i:i+256]
  all_fields=compress(a.query[ids],a.query,dest[ids],weights[ids])
  for key,k,m in [('sure_dual_agree','broad_sure','dual_agree'),('early_dual','aligned_minimal_first','dual')]:
   comp[key][ids]=score(all_fields,a.known,k,(m,),a.prior)[0][m]
 return comp,receipt
def main():
 contract=freeze();a=remote(materials());PLACEBO.mkdir(exist_ok=True,parents=True)
 packet=dict(script=sha(Path(__file__)),contract=contract,repetitions=REPEATS,begin=BEGIN)
 first=time.monotonic()
 for k in ('forward','mixed'):
  for j in range(REPEATS):
   path=PLACEBO/f'{k}_{j:02d}.json';f=path.with_suffix('.npz')
   if path.exists():
    old=load(path)
    assert old['source']==packet and old['data']==sha(f)
    continue
   comp,note=predict(a,k,j)
   save(f,**comp)
   dump(path,dict(source=packet,permutation=note,data=sha(f)))
   print(k,j,round(time.monotonic()-first,1),'s',note['links'],flush=True)
if __name__=='__main__':main()
