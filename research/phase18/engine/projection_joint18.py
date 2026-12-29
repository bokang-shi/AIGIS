"""Development Joint Prediction over a fixed, deduplicated library.

Only molecular features reach this stage. The annotations are inherited
from the contact models. No activity or provenance metadata enter the graph.
"""
import sys,gc,math,time,collections
import numpy as np,torch
from paths18 import *
from spatial_prior18 import ContactSurface
from structure_joint18 import pool
APP=('808984f18322adf854388bd37bf3d846d59151350577043253d651c726e5fa84',
     '1490c316d3fc8020efa7dad1ea5706514b198e6679ca42efb7785a5761a09d14')
LIB='33d0c219f3b9c6439eafda424ca0261926e03d341d22bb0305d43bb58efc133d'
PRIOR='2b037baa0e2be74948d418c7ba4807ac4f5cbf76db04521d3a04b598791ae366'
PROJ=O/'joint_structure'
def inputs():
 assert sha(J/'joint_structure_lib.json')==LIB and sha(J/'structure_nomination_history.json')==PRIOR
 lib=verified('joint_structure_lib');verified('structure_nomination_history')
 x=read(PROJ/'combined.npz')
 fp=[];p=[]
 for j,n in enumerate(('offaxis','supported_late')):
  f=I/'evaluation'/(n+'.npz');g=A/'geometry/contact23'/('application_'+n+'.npz')
  assert sha(f)==lib['pins'][n][0] and sha(g)==APP[j]
  d=read(g,'physical','any_alias','panel_sha256','origin')
  ix=np.flatnonzero(~d['any_alias'])
  assert np.array_equal(d['origin'][ix],ix)and np.array_equal(ix,x['origin'][x['panel']==j])
  assert str(d['panel_sha256'])==sha(f)
  fp.append(read(f,'five')['five'][ix]);p.append(d['physical'][ix])
 return x,np.concatenate(fp),np.concatenate(p)
def leaders(scores,k):
 # Reproducible cutoff and order under quantized-score ties.
 val,idx=scores.topk(k+1,dim=1)
 tied=(val[:,:-1]==val[:,1:]).any(1)
 if tied.any():
  idx[tied]=torch.argsort(scores[tied],dim=1,descending=True,stable=True)[:,:k+1]
 return idx[:,:k]
def predict(label,surf,graph,fp,p):
 tag='projected_joint_'+label
 if (J/(tag+'.json')).is_file():verified(tag);return
 n=len(p);N=20429;known=surf.known
 h=read(O/'spatial/historical.npz',label+'_mean',label+'_sd',label+'_counts','known')
 assert np.array_equal(h['known'],known.cpu().numpy())
 mu,sd=[torch.as_tensor(h[label+'_'+k],device='cuda')for k in ('mean','sd')]
 count=torch.as_tensor(h[label+'_counts'][:12].sum(0),device='cuda')
 pop=(1.+count.float()).log()
 reps=graph['representative'];grp=graph['group']
 assert len(reps)==43084 and np.array_equal(grp[reps],np.arange(len(reps)))
 tic=time.time();m=torch.empty((len(reps),N),device='cuda',dtype=torch.float16)
 def project(q):
  return surf.predict(surf.encode(fp[q],p[q]))[label]
 for i in range(0,len(m),128):
  loc=reps[i:i+128];m[i:i+len(loc)]=project(loc).half()
 stamp(label,'unique',round(time.time()-tic,2))
 out=collections.defaultdict(list)
 scorelib=m.mean(0,dtype=torch.float32)
 for j in range(0,n,80):
  rows=np.arange(j,min(j+80,n))
  idx=grp[rows]
  ids,sims,null=[torch.as_tensor(graph[k][idx],device='cuda')for k in ('index','similarity','scrambled')]
  trust=((sims[:,:1]-.30)/.38).clip(0.,1.)
  rk=torch.arange(1,sims.shape[1]+1,device='cuda').float()
  w=torch.softmax(11.*sims-.23*rk.log(),1)
  confidence=torch.softmax(24.*sims-.42*rk.log(),1)
  mean=pool(m,ids,w)
  random=pool(m,null,w)
  local=pool(m,ids[:,:8],confidence[:,:8]/confidence[:,:8].sum(1,keepdim=True))
  direct=project(rows)
  ordinary=torch.lerp(direct,mean,.72*trust)
  def rank(key,z):
   assert z.isfinite().all()
   full=leaders(z,12);hidden=leaders(z.masked_fill(known[None],-1e5),12)
   out[key+'_all'].append(full.short().cpu().numpy());out[key+'_u'].append(hidden.short().cpu().numpy())
   out[key+'_values'].append(z.gather(1,hidden).half().cpu().numpy())
  rank('individual',direct)
  rank('kernel',ordinary)
  rank('compact',torch.lerp(direct,local,.60*trust))
  rank('random',torch.lerp(direct,random,.72*trust))
  rank('centered',direct+.90*trust*(mean-scorelib))
  rank('counterfactual',direct+.75*trust*(mean-random))
  rank('residual',direct+.65*trust*(mean-mu)/sd.clamp_min(.55))
  rank('prevalence',ordinary+.35*pop)
  rank('specificity',ordinary-.34*pop)
  if j%8000==0:stamp(label,j,round(time.time()-tic,2))
 f=PROJ/('projected_'+label+'.npz')
 save(f,**{k:np.concatenate(v)for k,v in out.items()},origin=graph['origin'],panel=graph['panel'])
 done(tag,[f],input=[LIB,PRIOR,*APP],seconds=time.time()-tic,source=sha(Path(__file__)),
   geometry=sha(Path(__file__).with_name('spatial_prior18.py')),mode='Joint Prediction')
@torch.inference_mode()
def run(arms):
 assert LOCAL and SCOPE=='publication'
 torch.cuda.set_per_process_memory_fraction(.43)
 torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
 surf=ContactSurface();graph,fp,p=inputs()
 for k in arms:
  predict(k,surf,graph,fp,p);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run(sys.argv[1:]or['cover_standard','site','sequence_joint'])
