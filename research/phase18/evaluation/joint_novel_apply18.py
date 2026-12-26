"""Run the historical first-study learner on unlabelled development slates only.

For the strict disjoint stress, even the reference popularity statistics
exclude all representatives connected by study, scaffold or chemical keys.
For the forward setting, the response fields come only from the earlier
representatives and the current independent input.
"""
from joint_panel_apply18 import *
from joint_novel_api18 import Novel,arrange
import joint_novel_evidence18 as ne
import joint_novel_api18 as api
MODEL='144014316052ff7471814d7cc4d5f05e21eb9d8634d01531834db729d4940852'
def folder(local):
 base=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'if local else Path(os.environ['RUN'])/'workstation'
 return base/'evaluation/broad_joint/first_study'
def enroll(local):
 f=custody(['chemistry',*('horizon_'+k for k in DEV)],local)
 a=load_direct(local)
 group=read(f['chemistry'],'info')['info'][:,2]
 arrays=[]
 for j,k in enumerate(DEV):
  p=read(f['horizon_'+k],'origin',*ne.CHANNEL)
  roster=a.origin[a.sources==j]
  assert np.array_equal(p['origin'][roster],roster)
  arrays.append(np.stack([p[key][roster]for key in ne.CHANNEL],axis=1))
 del p
 v=ne.checked(np.concatenate(arrays))
 assert not np.isin(v,np.unique(a.ids)).any()
 return a,v,group
def disjoint(v,index,group,reps,p,s,model,progress=None):
 # The subtraction is performed before smoothing. The small tolerance only
 # absorbs floating-point round-off in the mass of a very large component.
 reference=ne.background(v,reps)
 results={};gates={}
 for z,k in enumerate(np.unique(group[index])):
  ids=np.flatnonzero(group[index]==k);chosen=index[ids]
  omit=reps[group[reps]==k]
  assert 0<len(omit)<len(reps)
  removal=ne.background(v,omit)
  profile=[]
  for x,y,c in zip(reference,removal,(1.,1.,.4,.25),strict=True):
   exact=x*(len(reps)+2.)-y*(len(omit)+2.)+c
   assert exact.min()>=c-.008
   profile.append(np.maximum(exact,c)/(len(reps)-len(omit)+2.))
  assert not ((group[p[chosen]]==k)&(p[chosen]>=0)).any()
  for j in range(0,len(chosen),64):
   part=chosen[j:j+64]
   top,columns,features,manual=ne.surface(v[part],v,p[part],s[part],profile)
   for method,value in model.rate(top,columns,features,manual).items():
    u,h=arrange(top,value);ii=ids[j:j+64]
    if method not in results:
     results[method]=np.empty((len(index),12),'i4');gates[method]=np.empty((len(index),4),'f')
    results[method][ii]=u;gates[method][ii]=h
  if progress is not None:progress(z*64,len(index))
 return results,gates
def earlier(v,reps,p):
 look=np.full(len(v),-1,'i4');look[reps]=np.arange(len(reps))
 ix=np.where(p>=0,look[p],-1)
 assert np.array_equal(ix<0,p<0)
 return v[reps],np.arange(len(reps),dtype='i4'),ix
def run(mode,threads,probe):
 assert sha(SPEC)==SIG and mode in CONDITIONS
 t0=time.monotonic();library()
 code={k:sha(HERE/k)for k in ('joint_novel_apply18.py','joint_novel_api18.py','joint_novel_evidence18.py',
    'joint_panel_apply18.py','joint_panel_response18.py','joint_panel_fit18.py')}
 if not probe:
  path=directory()/'first_study'/(mode+'.npz')
  note=path.with_suffix('.json')
  if note.exists():
   old=jsonread(note)
   assert old['source']==SIG and old['models']==MODEL and old['code']==code and old['data']==sha(path)
   print('verified',mode,old['data']);return
 a,v,group=enroll(probe)
 model=Novel(folder(probe),MODEL,threads)
 p,s,info=graph(a,mode)
 ids=np.arange(len(v),dtype='i4')
 if mode.startswith('forward'):
  j,r=np.nonzero(p>=0)
  assert (a.first[p[j,r]]==2024).all()and(a.first[j]==2025).all()
  ids=ids[a.novel]
 if probe:ids=np.r_[ids[:96],ids[-64:]]
 def show(k,n):
  if k%8192==0:print('processed',mode,k,n,round(time.monotonic()-t0,1),flush=True)
 if mode=='disjoint':
  y,h=disjoint(v,ids,group,a.direct_reps,p,s,model,show)
 else:
  if mode.startswith('forward'):context,reps,links=earlier(v,a.prior_reps,p[ids])
  else:context,reps,links=v,a.direct_reps,p[ids]
  y,h=model.predict(v[ids],context,links,s[ids],reps,progress=show)
  # The same eligibility, reference and evidence fields must produce the
  # same ranks for singleton and repeated calls, including hidden siblings.
  check=np.array([len(ids)-1,0,7,7])
  alt,g=model.predict(v[ids[check]],context,links[check],s[ids[check]],reps,batch=3)
  for k in api.METHODS:
   np.testing.assert_array_equal(alt[k],y[k][check])
   np.testing.assert_allclose(g[k],h[k][check],rtol=0,atol=.00001)
 if mode=='mixed':
  y['solo'],h['solo']=model.solo(v[ids])
  check=np.r_[5,4,4,15]
  one,_=model.solo(v[ids[check]],batch=1)
  np.testing.assert_array_equal(y['solo'][check],one)
 if probe:
  print('passed',mode,len(y),{k:float(h[k][:,0].mean())for k in ('transport','counter')});return
 vectors={k:w.astype('i2')for k,w in y.items()}
 for k in ('transport','counter','distinct'):vectors[k+'_gate']=h[k]
 vectors['index']=ids
 write(path,**vectors)
 rec=dict(job=os.environ['PBS_JOBID'],code=code,source=SIG,models=MODEL,mode=mode,seconds=time.monotonic()-t0,
    graph=stamp(p),assignment=info,rows=len(ids),roster=stamp(v),order=stamp(ids),fields={k:stamp(w)for k,w in vectors.items()},
    bytes=path.stat().st_size,data=sha(path))
 write(note,rec)
 print('complete',mode,rec['bytes'],sha(note))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 p=argparse.ArgumentParser()
 p.add_argument('--slot',type=int,required=True,choices=range(1,len(CONDITIONS)+1))
 p.add_argument('--threads',type=int,default=2)
 p.add_argument('--probe',action='store_true')
 t=p.parse_args();run(CONDITIONS[t.slot-1],t.threads,t.probe)
