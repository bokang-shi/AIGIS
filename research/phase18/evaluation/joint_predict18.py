"""Freeze independent rankings, then compute bounded Joint Prediction.

Inputs are unlabelled, deduplicated chemistry and independent target lists.
The generator loads no affinity, weak sign, study, ground-truth target or
assay score. Library evidence is a single pass over the original predictions.
"""
from joint_graph18 import *
from scipy.special import expit
import re

T=20429
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
WIDTH=32
EXTRA=24
CAP=3
PROTECT=2
ARMS=('review','expanded','contrast','random_review','random_expanded','random_contrast')
PARAMS=dict(max_neighbors=K,peer_depth=WIDTH,max_added_nominees=EXTRA,max_changes=CAP,
    protected_members=PROTECT,temperature=17,gate_midpoint=.49,gate_slope=15,
    review_weight=1.35,contrast_weight=1.65,external_anchor=24,margin=.08,
    min_similarity=.25,contrast_smoothing=.06)
def allowed_method(s):
 if 'smoke'in s.lower()or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_.-]*',s):
  raise ValueError('expected a completed family/method prediction')
 return s.split('/')
def get_base(root,results,journal,panel,method,chem):
 family,name=allowed_method(method)
 p=results/family/panel/(name+'.npz');path='results/'+p.relative_to(results).as_posix()
 h=sc._sha(p);hits=[]
 for f in sorted(journal.glob('*.json')):
  if 'smoke'in f.stem.lower():continue
  rec=json.loads(f.read_text(encoding='utf8'))
  if not isinstance(rec,dict)or not isinstance(rec.get('files'),dict):continue
  options={k.replace('\\','/'):v for k,v in rec['files'].items()}
  if path in options and options[path]==h:
   hits.append(dict(journal=f.name,journal_sha=sc._sha(f),job=str(rec.get('job','')),release=rec.get('release',''),utc=rec.get('utc','')))
 if not hits:raise ValueError('no matching completed independent journal for '+path)
 z=sc._read(p,'method','source_sha','axis_sha256','top','order')
 if str(z['method'])!=name or str(z['source_sha'])!=str(chem['source_sha']) or str(z['axis_sha256'])!=AXIS:raise ValueError('wrong base identity')
 n=len(chem['ix']);top=sc._top(z['top'],n,T,minimum=WIDTH);order=sc._top(z['order'],n,T)
 if order.shape[1]!=10:raise ValueError('independent order must contain ten proteins')
 if sc._sha(p)!=h:raise ValueError('independent file changed while reading')
 return top,order,dict(prediction=path,sha256=h,axis_sha256=AXIS,source_sha=str(chem['source_sha']),**max(hits,key=lambda x:x['utc']))
def front(top,order):
 """Respect the frozen top ten, followed by remaining ranked nominees."""
 if np.array_equal(top[:,:10],order):return top
 n,width=top.shape;v=np.empty_like(top);v[:,:10]=order
 for j in range(0,n,512):
  sl=slice(j,j+512);rest=~(top[sl,:,None]==order[sl,None,:]).any(axis=2)
  keep=rest&(np.cumsum(rest,axis=1)<=width-10)
  v[sl,10:]=top[sl][keep].reshape(-1,width-10)
 return sc._top(v,n,T,width)
def weighted(sim):
 m=sim[:,0]
 weight=np.exp(17.*(sim-m[:,None]))*(sim>0.)
 weight/=np.maximum(weight.sum(1,keepdims=True),1.)
 trust=expit(15.*(m-.49))*(m>=.25)
 return weight,trust.astype('f4')
def select(scores,labels):
 """Keep the original leading two in the result. Permit at most three challengers."""
 n=len(scores);r=np.arange(n)[:,None]
 a=PROTECT+np.argsort(scores[:,PROTECT:10],axis=1,kind='stable')[:,:CAP]
 b=10+np.argsort(-scores[:,10:],axis=1,kind='stable')[:,:CAP]
 chosen=np.tile(np.arange(10),(n,1))
 test=scores[r,b]>scores[r,a]+.08
 chosen[r,a]=np.where(test,b,a)
 rank=np.argsort(-scores[r,chosen],axis=1,kind='stable')
 order=labels[r,chosen[r,rank]]
 if np.any(order<0):raise ValueError('padding reached a final list')
 return order.astype('u2')
def new_candidates(votes,targets,existing):
 r=np.arange(len(existing))[:,None]
 values=votes[r,existing].copy()
 votes[r,existing]=-1
 sorted_ids=np.sort(targets,axis=1)
 prev=np.zeros_like(sorted_ids,dtype=bool)
 prev[:,1:]=sorted_ids[:,1:]==sorted_ids[:,:-1]
 score=votes[r,sorted_ids];score[prev]=-1
 keep=np.argsort(-score,axis=1,kind='stable')[:,:EXTRA]
 cols=sorted_ids[r,keep];s=score[r,keep];ok=s>0
 return values,np.where(ok,cols,-1),np.where(ok,s,0.)
def apply(base,chem,graph,block=512):
 group,rep=chem['duplicate'],chem['representative']
 pool=graph['library'];near=graph['neighbors'];rand=graph['scrambled'];sim=graph['similarity']
 audit(pool,near,sim,rand)
 assert np.array_equal(group[rep],np.arange(len(rep)))
 m=len(rep);n,width=base.shape
 assert len(group)==n and len(pool)==m and len(np.unique(rep))==m
 result={name:np.empty((n,10),'u2')for name in ARMS}
 result.update({k:np.full((n,EXTRA),-1,'i2')for k in ['added','random_added']})
 if not (sim[:,0]>=.25).any():
  for name in ARMS:result[name][:]=base[:,:10]
  return result
 counts=np.bincount(pool)
 donor=base[rep,:WIDTH].astype('i4')
 # One vote distribution per chemical identity. The per-library background
 # contains only the members of that library and excludes the recipient itself.
 unit=1./np.sqrt(1.+np.arange(WIDTH,dtype='f4'))
 bg=csr_matrix((np.tile(unit,m),(np.repeat(pool,WIDTH),donor.ravel())),shape=(len(counts),T),dtype='f4')
 bg.sum_duplicates();bg.sort_indices()
 weights,trust=weighted(sim)
 rank_prior=-np.log(1.+np.arange(width,dtype='f4'))
 prior=np.r_[rank_prior,np.full(EXTRA,-np.log(24.),'f4')]
 scratch=np.zeros((block,T),'f4')
 loc=np.arange(block)[:,None]
 for first in range(0,n,block):
  sl=slice(first,first+block);g=group[sl];k=len(g);r=loc[:k];b=base[sl]
  li=pool[g];unique,inv=np.unique(li,return_inverse=True);inv=inv.ravel()
  total=bg[unique].toarray();u=scratch[:k]
  gate=trust[g,None]
  for key,peers in [('','neighbors'),('random_','scrambled')]:
   donors=graph[peers][g]
   assert not np.any(donors==g[:,None])
   ids=donor[donors.clip(min=0)].reshape(k,-1)
   ballot=(weights[g,:,None]*unit[None,None,:]).reshape(k,-1)
   u.fill(0.)
   np.add.at(u,(r,ids),ballot)
   current,extra,extra_val=new_candidates(u,ids,b)
   result[key+'added'][sl]=extra
   labels=np.column_stack([b,extra]);values=np.column_stack([current,extra_val])
   score=prior[None,:]+1.35*gate*np.log1p(12.*values)
   score[labels<0]=-np.inf
   result[key+'review'][sl]=select(score[:,:width],b)
   result[key+'expanded'][sl]=select(score,labels)
   # The contrast model gives more weight to support that is unusually strong
   # for this query relative to other members of its own library.
   u.fill(0.);u[r,donor[g]]=unit
   safe=labels.clip(min=0)
   bgvote=np.maximum(total[inv[:,None],safe]-u[r,safe],0)/np.maximum(counts[li,None]-1,1)
   support=np.clip(np.log((.06+values)/(.06+bgvote)),-1.0,2.3)
   contrast=prior[None,:]+1.65*gate*support
   contrast[labels<0]=-np.inf
   result[key+'contrast'][sl]=select(contrast,labels)
 base10=base[:,:10]
 for k in ARMS:
  v=sc._top(result[k],n,T,minimum=10)
  same=(v[:,:,None]==base10[:,None,:]).any(1)
  assert same[:,:PROTECT].all() and (same.sum(1)>=10-CAP).all()
  off=trust[group]==0
  assert np.array_equal(v[off],base10[off])
 for k in ['added','random_added']:
  z=sc._top(result[k],n,T,pad=True)
  for j in range(0,n,1024):
   sl=slice(j,j+1024)
   assert not (base[sl,:,None]==z[sl,None,:]).any()
 return result

def run(opt):
 root,data,work=paths(opt)
 family,method=allowed_method(opt.method)
 chemfile=data/('joint_groups_'+opt.panel+'.npz');chem=sc._read(chemfile,'panel','ix','source_sha','duplicate','representative')
 assert str(chem['panel'])==opt.panel
 top,order,receipt=get_base(root,opt.results or root/'results',opt.journal or root/'journal',opt.panel,opt.method,chem)
 base=front(top,order)
 group_path=work/'graphs'/opt.panel;folder=work/'frozen'/opt.panel/family/method
 cfg=dict(protocol='joint-prediction-v1',panel=opt.panel,method=opt.method,base=receipt,
      chemistry_sha=sc._sha(chemfile),generator_sha=sc._sha(Path(__file__)),helper_sha=sc._sha(Path(__file__).with_name('joint_graph18.py')),
      params=PARAMS,job=os.getenv('PBS_JOBID','local'))
 frozen=folder/'independent.npz';identity={k:v for k,v in cfg.items()if k!='job'}
 if (folder/'independent.json').exists():
  old=json.loads((folder/'independent.json').read_text(encoding='utf8'))
  if old['inputs']!=identity or old['output_sha256']!=sc._sha(frozen):
   raise ValueError('frozen prediction identity changed. Use a separate output root.')
 else:
  npout(frozen,order=order.astype('u2'),base=base.astype('u2'))
  jsonout(folder/'independent.json',dict(inputs=identity,output_sha256=sc._sha(frozen),job=cfg['job']))
 receipts={}
 for design in opt.design or DESIGNS:
  tic=time.perf_counter();file=group_path/(design+'.npz');meta=group_path/(design+'.json')
  log=json.loads(meta.read_text(encoding='utf8'))
  if log['output_sha256']!=sc._sha(file)or log['inputs']['panel']!=opt.panel or log['inputs']['chemistry_sha']!=cfg['chemistry_sha']:
   raise ValueError('wrong library graph or digest')
  g=sc._read(file,'library','neighbors','similarity','scrambled')
  dest=folder/(design+'.npz');commit=folder/(design+'.json')
  stamp=dict(**identity,design=design,graph_sha=log['output_sha256'],independent_sha=sc._sha(frozen))
  if commit.exists():
   done=json.loads(commit.read_text(encoding='utf8'))
   if done['inputs']!=stamp:raise ValueError('existing result belongs to a different release')
   if opt.resume and dest.is_file()and done['output_sha256']==sc._sha(dest):
    print(opt.panel,opt.method,design,'verified',flush=True);receipts[design]=sc._sha(commit);continue
  x=apply(base,chem,g,opt.block)
  if design=='singleton':
   assert all(np.array_equal(x[k],order)for k in ARMS)
  npout(dest,**x)
  elapsed=round(time.perf_counter()-tic,3)
  jsonout(commit,dict(inputs=stamp,output_sha256=sc._sha(dest),job=cfg['job'],seconds=elapsed))
  receipts[design]=sc._sha(commit)
  print(opt.panel,opt.method,design,elapsed,'s',flush=True)
 jsonout(folder/'ready.json',dict(config=cfg,commits=receipts))
def main():
 ap=argparse.ArgumentParser(description=__doc__);args(ap)
 ap.add_argument('--method',required=True);ap.add_argument('--results',type=Path);ap.add_argument('--journal',type=Path)
 ap.add_argument('--block',type=int,default=512)
 opt=ap.parse_args()
 if not 1<=opt.block<=2048:raise ValueError('invalid block size')
 run(opt)
if __name__=='__main__':main()
