"""Protein-level prior and molecule-specific deviations under a frozen historical bank.
No other test molecules or outcome features enter an individual prediction.
"""
from projection_joint18 import inputs,leaders,ContactSurface,APP,LIB,PRIOR
from paths18 import *
import collections,torch
NAMES=('site','cover_standard')
ROOT=O/'independent_structure'
def moments(key,dev):
 h=read(O/'spatial/historical.npz',*(key+'_'+s for s in ('mean','sd','counts')),'known','observed')
 mu,sd=[torch.tensor(h[key+'_'+k],device=dev)for k in ('mean','sd')]
 x=torch.tensor(h[key+'_counts'][:12].sum(0),device=dev).float()
 assert mu.shape==sd.shape==x.shape==(20429,)and sd.min()>.05
 return mu,sd,(1.+x).log(),torch.tensor(h['known'],device=dev),torch.tensor(h['observed'],device=dev)
def alternatives(x,s):
 mu,sd,pop,_,_=s
 delta=x-mu
 z=delta/sd
 # The first two constant models are genuine ligand-blind controls.
 yield 'static',mu[None].expand_as(x)
 yield 'frequency',pop[None].expand_as(x)
 yield 'individual',x
 yield 'toward',mu+.28*delta
 yield 'partial',mu+.55*delta
 yield 'count',x+.35*pop
 yield 'surprise',z
 yield 'relative',x-.4*mu
 yield 'evidence',.50*pop+z
 yield 'adapt',mu+.30*z
 yield 'reversal',mu-.28*delta
 yield 'rare',x-.34*pop
@torch.inference_mode()
def run():
 assert LOCAL and SCOPE=='publication'
 tag='projected_reference'
 if (J/(tag+'.json')).is_file():verified(tag);return
 t=time.time();dev='cuda';torch.cuda.set_per_process_memory_fraction(.47)
 torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
 surf=ContactSurface();which,fp,phys=inputs()
 # Only row addresses of the independent panels are retained.
 origin=which['origin'];panel=which['panel'];del which
 m={k:moments(k,dev)for k in NAMES}
 for k,s in m.items():assert torch.equal(s[3],surf.known)
 out=collections.defaultdict(list)
 for i in range(0,len(phys),128):
  sl=slice(i,i+128);value=surf.predict(surf.encode(fp[sl],phys[sl]))
  for key,s in m.items():
   for name,z in alternatives(value[key],s):
    z=z.masked_fill(surf.known[None],-1.e6);lead=leaders(z,12)
    assert torch.isfinite(z).all()and not surf.known[lead].any()
    out[key+'_'+name].append(lead.short().cpu().numpy())
  if i%8192==0:stamp(i,round(time.time()-t,2))
 f=ROOT/'priors.npz';save(f,origin=origin,panel=panel,**{k:np.concatenate(v)for k,v in out.items()})
 done(tag,[f],mode='Independent Prediction',source=sha(Path(__file__)),input=[LIB,PRIOR,*APP],geometry=sha(Path(__file__).with_name('spatial_prior18.py')),seconds=time.time()-t)
if __name__=='__main__':run()
