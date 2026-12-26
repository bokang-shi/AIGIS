"""Frozen direct forecast split from the assessment code.

The first three graph settings are supplied-library, earlier-only and
paper/scaffold-disjoint. The remaining negative controls reassign voters
while holding edge weights, year and source fixed. No response field from
a development query is loaded. All products are separate from production.
"""
from joint_panel_bank18 import *
from joint_panel_fit18 import library,TASKS,SIG
from joint_panel_response18 import Response,RECIPES,pack
from joint_broad_worker18 import MODES
from types import SimpleNamespace
CONDITIONS=('mixed','forward','disjoint','mixed_reassign','forward_reassign','mixed_matched')
def load_direct(local=False):
 f=custody(['peers','registration',*(k+'_8'for k in DEV)],local)
 d=read(f['registration'])
 index=read(f['peers'])
 assert tuple(index['methods'])==MODES
 ids=[];features=[]
 for j,k in enumerate(DEV):
  body=offer(f[k+'_8']);ix=d['origin'][d['sources']==j]
  assert np.array_equal(body['origin'][ix],ix)
  assert len(ix)==(2651,45100)[j]
  ids.append(body['ids'][ix]);features.append(body['features'][ix])
 del body
 return SimpleNamespace(**d,ids=np.concatenate(ids),features=np.concatenate(features),
   peers=index['ids'],weights=index['scores'])
def assignment(a,mode,seed,matched=False):
 # The additional matched placebo assigns the same rough historical
 # frequency of the leading direct teacher, controlling for genericness.
 j=MODES.index(mode);old=a.peers[:,j];scores=a.weights[:,j]
 index=a.prior_reps if mode=='forward'else a.direct_reps
 stable=a.sources[index]*2+(a.first[index]-2024)
 if matched:
  count=a.features[index,:,18]
  score=a.features[index,:,0:18:3].astype('f').mean(2)
  winner=ep.gather(count,score.argmax(1)[:,None])[:,0]
  group=np.zeros(len(index),'i4')
  for label in np.unique(stable):
   chosen=np.flatnonzero(stable==label);block=chosen[np.argsort(winner[chosen],kind='stable')]
   bin_count=min(8,max(1,len(block)//192))
   for h,s in enumerate(np.array_split(block,bin_count)):group[s]=h
  stable=stable*16+group
 lookup=np.full(len(a.sources),-1,'i4');lookup[index]=np.arange(len(index))
 active=(scores>ep.MIN)&(old>=0)
 q,r=np.nonzero(active)
 src=old[q,r];rows=lookup[src]
 assert (rows>=0).all()
 vals=np.arange(len(index))
 rng=np.random.default_rng(seed)
 for label in np.unique(stable):
  group=np.flatnonzero(stable==label)
  assert len(group)>120
  vals[group]=rng.permutation(group)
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
 for i in fault():
  pool=np.flatnonzero(stable==stable[i]);swapped=False
  for z in rng.permutation(pool):
   if z==i or z==vals[i] or i==vals[z]:continue
   if conflicts(i,vals[z])or conflicts(z,vals[i]):continue
   vals[z],vals[i]=vals[i],vals[z]
   swapped=True;break
  if not swapped:raise ValueError('No admissible placebo permutation')
 assert len(fault())==0 and (stable[vals]==stable).all()and np.array_equal(np.sort(vals),np.arange(len(index)))
 dest=np.full_like(old,-1);dest[q,r]=index[vals[rows]]
 assert (dest[q,r]!=src).all()
 assert np.array_equal(active.sum(1),(dest>=0).sum(1))
 return dest,np.where(active,scores,0.),dict(mapping=stamp(vals),seed=seed,matched=matched,strata=int(len(np.unique(stable))))
def graph(a,mode):
 base=mode.split('_')[0]
 if mode.endswith(('_reassign','_matched')):
  return assignment(a,base,2701141+100*MODES.index(base),matched=mode.endswith('_matched'))
 i=MODES.index(mode)
 return a.peers[:,i],a.weights[:,i],{}
def model_card(d):
 marker={};fits={}
 for key in TASKS:
  path=d/'fit'/(key+'.json')
  card=jsonread(path)
  assert card['source']==SIG and card['tag']==key and card['script']==sha(HERE/'joint_panel_fit18.py')
  for j,h in card['inputs'].items():assert sha(d/f'history/{j}.json')==h
  marker[key]=sha(path);fits[key]=card['model']
 return marker,fits
def predict(mode,threads,probe):
 assert sha(SPEC)==SIG and mode in CONDITIONS
 start=time.monotonic()
 d=directory()
 code={k:sha(HERE/k)for k in ('joint_panel_fit18.py','joint_panel_apply18.py','joint_panel_response18.py')}
 lineage,fits=model_card(d)
 path=d/'direct'/(mode+'.npz');note=path.with_suffix('.json')
 if not probe and note.exists():
  old=jsonread(note)
  assert old['source']==SIG and old['code']==code and old['models']==lineage and old['data']==sha(path)
  return
 library()
 predictor=Response(d/'fit',fits,threads)
 a=load_direct();peers,sim,info=graph(a,mode)
 if mode.startswith('forward'):
  q,j=np.nonzero((peers>=0)&(sim>ep.MIN))
  assert a.novel[q].all()and(a.first[peers[q,j]]==2024).all()
 assert not ((peers==np.arange(len(peers))[:,None])&(sim>ep.MIN)).any()
 print('loaded',mode,len(peers),time.monotonic()-start,flush=True)
 features=pack(a.ids,a.features,ep.LABELS)
 n=len(peers)
 select=np.arange(n) if not mode.startswith('forward')else np.flatnonzero(a.novel)
 if probe:select=select[:157]
 def report(k,n):
  if k%7680==0:print(mode,'query',k,'of',n,'seconds',round(time.monotonic()-start,1),flush=True)
 def slice_inputs(ix):
  return {'ids':features['ids'][ix],'local':features['local'][ix],'columns':features['columns']}
 out,signal=predictor.predict(slice_inputs(select),peers[select],sim[select],reference=features,callback=report)
 # Re-evaluate repeated rows, reverse order and a singleton independently.
 for keep in (np.r_[0,len(select)-1,4,4,1],np.array([1])):
  q=select[keep]
  alt,trial=predictor.predict(slice_inputs(q),peers[q],sim[q],reference=features,batch=3)
  for key in RECIPES:
   np.testing.assert_array_equal(out[key][keep],alt[key])
   np.testing.assert_allclose(signal[key][keep],trial[key],atol=2e-6,rtol=0.)
 if probe:return
 arrays={k:v.astype('i2')for k,v in out.items()}
 # Keep calibrated first-place evidence only for prespecified variants.
 for k in ('self','joint','measured'):arrays[k+'_gate']=signal[k]
 arrays['index']=select.astype('i4')
 write(path,**arrays)
 card=dict(job=os.environ['PBS_JOBID'],source=SIG,mode=mode,models=lineage,code=code,seconds=time.monotonic()-start,
      proposal=stamp(a.ids),graph=stamp(peers),assignment=info,rows=len(select),order=stamp(select.astype('i4')),
      fields={k:stamp(v)for k,v in arrays.items()},data=sha(path),bytes=path.stat().st_size)
 write(note,card);print('complete',mode,card['bytes'],sha(note),flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 p=argparse.ArgumentParser()
 p.add_argument('--slot',type=int,required=True,choices=range(1,len(CONDITIONS)+1))
 p.add_argument('--threads',type=int,default=4);p.add_argument('--probe',action='store_true')
 args=p.parse_args()
 predict(CONDITIONS[args.slot-1],args.threads,args.probe)
