"""Single-pass chemistry-only Joint Prediction. No outcome source is opened."""
import joint_graph18 as graph
import joint_predict18 as jp
from pathlib import Path
import argparse,json,time,os
import score18 as sc
import numpy as np

AXIS=20429
ORDER='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
GATE='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
ALLOWED=('prot0','family1','supported_late','offaxis','offaxis_c34_clean','offaxis_natural')
DESIGNS=('singleton','scaffold_96','mixed_96','random_96','full')
STREAMS=('chosen','union_chosen')
MODES=('review','expanded','anchored')
ARMS=MODES+tuple('random_'+m for m in MODES)
DEPTH=24
SEED=203791
def emit(*a):print(time.strftime('%FT%TZ',time.gmtime()),*a,flush=True)
def files():
 return {k:sc._sha(Path(__file__).with_name(k))for k in ('joint_graph18.py','joint_peers.cpp','joint_predict18.py','score18.py','staged_joint18.py')}
def prepare(root,name):
 if name not in ALLOWED:raise ValueError(name)
 receipt=json.loads((root/(name+'.json')).read_text('utf8'));path=root/'inputs'/(name+'.npz')
 digest=sc._sha(path)
 assert receipt['inputs_sha']==digest and receipt['panel']==name
 want=('panel','axis_sha256','guard_sha','source_sha','prediction_sha','query_origin','fold','direct',
       'duplicate','representative','rep_r2','scaffold')+STREAMS
 with np.load(path,allow_pickle=False)as pre:assert set(pre.files)==set(want)
 d=sc._read(path,*want);reps=d['representative'];dup=d['duplicate'];n=len(dup)
 assert str(d['panel'])==name and str(d['axis_sha256'])==ORDER and str(d['guard_sha'])==GATE
 assert np.all(np.diff(d['query_origin'])>0) and len(d['query_origin'])==n
 assert np.array_equal(d['fold'][reps][dup],d['fold'])and np.array_equal(dup[reps],np.arange(len(reps)))
 assert d['rep_r2'].shape==(len(reps),256)and d['rep_r2'].dtype==np.uint8
 assert len(np.unique(d['rep_r2'].view('V256')))==len(reps)
 assert d['direct'].dtype==bool and len(d['direct'])==AXIS
 if name in ALLOWED[:2]:assert set(d['fold'].tolist())==set(range(5))
 else:assert np.all(d['fold']==5)
 for k in STREAMS:
  x=sc._top(d[k],n,AXIS,DEPTH,pad=True)
  assert np.all(x[:,:DEPTH]>=0)and np.all(d['direct'][x[:,:2]])
  assert np.all((~d['direct'][x[:,:10]]).sum(1)<=3)
 return d,digest
def libraries(d,design,seed):
 reps=d['representative'];fold=d['fold'][reps];s=d['scaffold']
 library=np.empty(len(reps),'i4');off=0
 for k in np.unique(fold):
  rows=fold==k
  gen=graph.group_libraries(s[rows],design,seed+int(k)*1009)
  library[rows]=off+gen;off+=int(gen.max())+1
 ix=np.argsort(library);same=np.diff(library[ix])==0
 assert (np.diff(fold[ix])[same]==0).all()
 return library
def neighborhood(data,design,engine,seed):
 ids=libraries(data,design,seed)
 neighbors,sim=engine(data['rep_r2'],ids,graph.K)
 random=graph.scrambled(ids,graph.K,seed+7723)
 graph.audit(ids,neighbors,sim,random)
 return dict(library=ids,neighbors=neighbors,scrambled=random,similarity=sim)
def protect(score,labels,direct):
 """Keep two leading ranks, then accept up to three profitable feasible swaps."""
 r=np.arange(len(labels));n=len(r)
 q=labels[:,2:10];z=labels[:,10:]
 eligible=direct[np.maximum(labels,0)]
 old_t=~eligible[:,2:10];new_t=~eligible[:,10:]
 used=(~eligible[:,:10]).sum(1)
 gain=score[:,None,10:]-score[:,2:10,None]
 change=new_t[:,None,:].astype('i1')-old_t[:,:,None].astype('i1')
 choice=np.tile(np.arange(2,10),(n,1))
 for _ in range(3):
  possible=np.where(used[:,None,None]+change<=3,gain,-np.inf)
  best=possible.reshape(n,-1).argmax(1)
  i,j=np.divmod(best,z.shape[1])
  mask=possible[r,i,j]>.08
  if not mask.any():break
  a,b,c=r[mask],i[mask],j[mask]
  choice[a,b]=c+10
  used[a]+=change[a,b,c]
  gain[a,b,:]=-np.inf;gain[a,:,c]=-np.inf
 idx=np.argsort(-score[r[:,None],choice],axis=1,kind='stable')
 out=np.column_stack((labels[:,:2],labels[r[:,None],np.take_along_axis(choice,idx,axis=1)]))
 assert np.all(out>=0) and np.all((~direct[out]).sum(1)<=3)
 return out
def vote(d,neighbors,stream,block=256):
 base=d[stream].astype('i4');n,width=base.shape;dup=d['duplicate'];rep=d['representative']
 unit=1./np.sqrt(1.+np.arange(DEPTH,dtype='f4'))
 donors=base[rep,:DEPTH];assert (donors>=0).all()
 weights,trust=jp.weighted(neighbors['similarity'])
 prior=-np.log(1.+np.arange(width,dtype='f4'))
 prior=np.r_[prior,np.full(jp.EXTRA,-np.log(24.),'f4')]
 out={k:np.empty((n,10),'u2')for k in ARMS}
 if not trust.any():
  for k in out:out[k][:]=base[:,:10]
  return out
 scratch=np.zeros((block,AXIS),'f4')
 for i in range(0,n,block):
  sl=slice(i,i+block);g=dup[sl];r=np.arange(len(g))[:,None]
  b=base[sl];valid=np.where(b>=0,b,b[:,[0]])
  ballot=(weights[g,:,None]*unit[None,None,:]).reshape(len(g),-1)
  for prefix,role in (('','neighbors'),('random_','scrambled')):
   index=neighbors[role][g]
   assert not (index==g[:,None]).any()
   ids=donors[index.clip(min=0)].reshape(len(g),-1)
   scratch[:len(g)].fill(0.)
   np.add.at(scratch,(r,ids),ballot)
   v,e,v2=jp.new_candidates(scratch[:len(g)],ids,valid)
   labels=np.column_stack((b,e))
   score=prior[None,:]+1.35*trust[g,None]*np.log1p(12.*np.column_stack((v,v2)))
   score[labels<0]=-np.inf
   out[prefix+'review'][sl]=jp.select(score[:,:width],b)
   out[prefix+'expanded'][sl]=jp.select(score,labels)
   out[prefix+'anchored'][sl]=protect(score,labels,d['direct'])
 for k,v in out.items():
  sc._top(v,n,AXIS)
  if k.endswith('anchored'):
   assert np.array_equal(v[:,:2],base[:,:2]) and np.all((~d['direct'][v]).sum(1)<=3)
  same=np.any(v[:,:,None]==base[:,None,:10],axis=1)
  assert same[:,:2].all() and np.all(same.sum(1)>=7)
  assert np.array_equal(v[trust[dup]==0],base[trust[dup]==0,:10])
 return out
def run(root,name,threads,native,resume,designs=DESIGNS):
 if name not in ALLOWED or not set(designs)<=set(DESIGNS):raise ValueError(name)
 start=time.time();dst=root/'frozen'/name
 dst.mkdir(exist_ok=True,parents=True)
 d,h=prepare(root,name)
 spec=dict(panel=name,inputs_sha=h,code=files(),seed=SEED,depth=DEPTH,axis=ORDER,prediction=str(d['prediction_sha']),
           origin=str(d['source_sha']),designs=list(designs),modes=list(ARMS))
 tmp=Path(os.getenv('TMPDIR',str(dst/'tmp')))
 engine=graph.native_engine(tmp,threads,native)
 if engine:
  x=d['rep_r2'][:110];pool=np.arange(len(x),dtype='i4')//35
  assert all(np.array_equal(a,b)for a,b in zip(engine(x,pool,graph.K),graph.scipy_engine(x,pool,graph.K)))
 commits={}
 for design in designs:
  path=dst/(design+'.npz');ticket=path.with_suffix('.json')
  if resume and path.exists()and ticket.exists():
   r=json.loads(ticket.read_text('utf8'))
   if r['spec']==spec and r['sha']==sc._sha(path):
    commits[design]=sc._sha(ticket);continue
  tick=time.time()
  if design=='singleton':
   pool=np.arange(len(d['representative']),dtype='i4')
   g=dict(library=pool,similarity=np.zeros((len(pool),graph.K),'f4'))
  else:g=neighborhood(d,design,engine or graph.scipy_engine,SEED+DESIGNS.index(design)*367)
  data=dict(library=g['library'],nearest=g['similarity'][:,0])
  for k in STREAMS:
   v=vote(d,g,k)
   for mode,x in v.items():data[k+'__'+mode]=x
  graph.npout(path,**data)
  graph.jsonout(ticket,dict(spec=spec,design=design,libraries=len(np.unique(g['library'])),sha=sc._sha(path),
   graph_engine='native' if engine else 'scipy',job=os.getenv('PBS_JOBID','local'),seconds=time.time()-tick))
  commits[design]=sc._sha(ticket)
  emit(name,design,round(time.time()-tick,2))
 assert sc._sha(root/'inputs'/(name+'.npz'))==h
 ready=dst/'ready.json'
 if resume and ready.is_file():
  old=json.loads(ready.read_text('utf8'))
  if old['spec']==spec and old['commits']==commits:return
 graph.jsonout(ready,dict(spec=spec,commits=commits,seconds=time.time()-start))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
 ap.add_argument('--panel',required=True,choices=ALLOWED);ap.add_argument('--threads',type=int,default=2)
 ap.add_argument('--native',choices=['auto','always','never'],default='auto');ap.add_argument('--resume',action='store_true')
 x=ap.parse_args();run(x.root,x.panel,x.threads,x.native,x.resume)
