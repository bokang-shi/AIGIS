"""Does a historical forecast strengthen the ligand-specific search?

Forecast a receptor having *any* reported assay support in a future window.
The receptor-only forecast is never described as molecular compatibility.
Evaluate two separate interaction priors and deliberately broken controls.
"""
from projection_prior18 import inputs,leaders,ContactSurface,APP,LIB,PRIOR,moments
from paths18 import *
from time_evaluate18 import load_estimate
import torch
def historical(dev):
 p,r,ep=load_estimate('2023_05','event')
 a,s,ap=load_estimate('2023_05','active')
 assert np.array_equal(p['risk'],a['risk'])
 v={}
 for k in ('closed_combined','linked_combined','closed_shuffle','biology_combined','recent_combined','change_combined'):
  y=.6*p[k]+.4*a[k];x=y-y[p['risk']].mean()
  v[k.split('_')[0]if not k.endswith('_shuffle')else 'shuffle']=torch.as_tensor(x,device=dev)
 return v,{'event':ep,'active':ap},torch.as_tensor(p['risk'],device=dev)
def sides(st,pr,x,known):
 # Inputs are the historical reference distribution and a current
 # molecule. No evaluation distribution, study, class or identity effect.
 u,du=st[:2];v,dv=pr[:2]
 a=x['site'];b=x['cover_standard']
 z=(a-u)/du;w=(b-v)/dv
 return dict(site=a,old_site=u[None]+.28*(a-u),lead=b,weak_prior=v[None]+.28*(b-v),
       support=u[None]+.85*v[None],relative=.49*z+.51*w,delta=.45*(a-u)+.55*(b-v),signal=.50*z+.50*b)
def ranks(p,d):
 first=d['support']
 adapt=d['old_site']+.85*d['weak_prior']
 interaction=d['relative'];m=d['signal']
 yield 'standard',d['site']
 yield 'projection',d['weak_prior']
 yield 'shared_static',first.expand_as(adapt)
 yield 'shared',adapt
 yield 'relative',interaction
 # Compare historical log-priority to direct binding evidence.
 fixed=p['closed'][None]
 balanced=adapt+.37*fixed
 yield 'closed_only',fixed.expand_as(adapt)
 yield 'closed_shared',balanced
 yield 'closed_static',torch.broadcast_to(first+.37*fixed,adapt.shape)
 yield 'closed_reverse',2*(first+.37*fixed)-balanced
 yield 'closed_shuffle',adapt+.37*p['shuffle']
 yield 'closed_site',d['site']+.54*fixed
 yield 'closed_projection',d['weak_prior']+.24*fixed
 yield 'time_interaction',interaction+.75*fixed
 yield 'time_conditional',m+.72*fixed
 yield 'time_evidence',fixed+.95*d['delta']
 yield 'linked',adapt+.37*p['linked']
 yield 'biology',adapt+.37*p['biology']
 yield 'change',adapt+.37*p['change']
 yield 'recent',adapt+.37*p['recent']
def launch(surface,m,priors,fp,phys,depth):
 x=surface.predict(surface.encode(fp,phys))
 d=sides(m['site'],m['cover_standard'],x,surface.known)
 out={}
 for key,z in ranks(priors,d):
  z=z.masked_fill(surface.known[None],-1.e6)
  assert torch.isfinite(z).all()
  k=leaders(z,depth);assert not surface.known[k].any()
  out[key]=k.short().cpu().numpy()
 return out
@torch.inference_mode()
def main():
 assert SCOPE=='publication' and LOCAL
 dev='cuda';torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.24)
 torch.backends.cuda.matmul.allow_tf32=False
 surface=ContactSurface();h,fp,phys=inputs();p,source,risk=historical(dev)
 assert torch.equal(risk,~surface.known)
 m={k:moments(k,dev)for k in ('site','cover_standard')}
 assert all(torch.equal(s[3],surface.known)for s in m.values())
 prior=read(O/'independent_structure/priors.npz','origin','panel','site_individual','cover_standard_toward')
 for name,index,depth in [('offaxis',0,184),('supported_late',1,12)]:
  key='time_nominate_'+name
  if (J/(key+'.json')).exists():verified(key);continue
  rows=np.flatnonzero(h['panel']==index)
  assert np.array_equal(h['origin'][rows],prior['origin'][rows])and (prior['panel'][rows]==index).all()
  from collections import defaultdict
  scores=defaultdict(list);tick=time.time()
  for at in range(0,len(rows),128):
   ix=rows[at:at+128]
   data=launch(surface,m,p,fp[ix],phys[ix],depth)
   for k,v in data.items():scores[k].append(v)
   if at==0:
    cols=np.array([5,0,13,5,4,17]);half=launch(surface,m,p,fp[ix[cols]],phys[ix[cols]],depth)
    for k,v in data.items():np.testing.assert_array_equal(half[k][:,:10],v[cols,:10])
   if at%8192==0:stamp(name,at,round(time.time()-tick,2))
  preds={k:np.vstack(v)for k,v in scores.items()}
  delta={}
  for k,base in [('standard','site_individual'),('projection','cover_standard_toward')]:
   delta[k]=int((preds[k][:,:12]!=prior[base][rows]).sum())
   assert delta[k]<=14
  out=O/'timeline'/('slate_'+name+'.npz');dest=tmp(out)
  with dest.open('wb')as f:np.savez_compressed(f,origin=h['origin'][rows],**preds)
  dest.replace(out)
  done(key,[out],source=sha(Path(__file__)),integrity=source,history=PRIOR,alias=LIB,geometry=APP,protocol='independent',
    comparison=delta,elapsed=time.time()-tick)
if __name__=='__main__':main()
