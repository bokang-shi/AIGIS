"""Structural and molecular evidence for historical pseudo-cold competition.

No assessment labels in this producer. The same feature function and score
normalisation serve both roles at every supported/unsupported split.
"""
import torch,numpy as np
from pathlib import Path
import os,sys,math,time,gc
import role_aggregate18 as hist
import spatial_reference18 as region
import paths18 as paths
from context_search18 import unpack
from atlas18 import confirmed
TC=region.TC
DIRECT_SHA='8b36c62331a9909c8254930e9a2ebf55abd5a715f9037f3ddce455d7472ec195'
CAL='c2e832206428555a3a789038e4b2a3eb70e559fb25c4acbca3d6d7a45ca2db87'
FIELDS=('site','measured_or_site','control_position','template_z','max_tanimoto','radius2','reference_count','site_residual')
GROUPS=(20,10,6,8,4,6)
NUM=sum(GROUPS)
N=20429
def template_index():
 r,idx=confirmed()
 f=hist.PRIVATE/'publication/results/atlas/offaxis/strict_calibration.npz'
 z=hist.signed_array(f,CAL);assert np.array_equal(idx,z['source'])
 pos=torch.as_tensor(r['recipient'],device='cuda').long();ent=torch.as_tensor(r['entity'],device='cuda').long()
 ref,pop=unpack(torch.as_tensor(r['fp'],device='cuda'))
 count=torch.bincount(pos,minlength=N).float()
 role=torch.as_tensor(r['frequency'],device='cuda').float()
 return (ref,pop,pos,ent,count,1./(1.+.17*role.log()),torch.as_tensor(z['bg'],device='cuda'))
def templates(fp,t):
 ref,pop,pos,ent,count,density,bg=t
 a,q=unpack(torch.as_tensor(fp,device='cuda'))
 for k in range(5):
  ab=(a[k]@ref[k].T).float()
  v=ab/(pop[k,None,:]+q[k,:,None]-ab).clamp_min(1.)
  if not k:mix=.36*v;r2=v
  else:mix.add_(v,alpha=.16)
 # Every query here has already passed the structural registration mask.
 # Keep a second exact-bit veto for the primary channel at inference.
 omit=r2>=1.
 mix[omit]=0.;r2[omit]=0.
 mu,sd,near=bg.T
 z=((mix-mu)/sd.clamp_min(.026)).clip(0.,12.)
 w=((mix-mix.mean(1)[:,None])/mix.std(1,correction=0).clamp_min(.026)[:,None]).clip(0.,12.)
 score=((z*.42+w*.42)+(mix-.5*near).clip(0.,1.)*4.2)*density
 score[omit]=0.
 def reduce(v):
  data=v.index_select(1,ent)
  out=data.new_zeros((len(v),N))
  out.scatter_reduce_(1,pos[None,:].expand_as(data),data,reduce='amax',include_self=True)
  return out
 return reduce(score)/(1.+.13*count.log1p()),reduce(mix),reduce(r2)
def single_bank(data,featured,dev='cuda'):
 mu=featured['site_mu'];s=featured['site_sd']
 tag=(torch.bincount(data[4],minlength=N)>0).float()
 assert int(tag.sum())==1412
 return mu,s,tag*math.log((N-1412.)/1412.)
def compute(x,fp,direct,observed,data,tpl,stats):
 import alternate as a
 mu,s,prior=stats
 chem,mixed,r2=templates(fp,tpl)
 vals=region.spatial(x,data)
 site=vals['site'];either=vals['max_site'];null=vals['null']
 site_dev=(site-mu)/s.clamp_min(.65)
 score=site+prior
 broad=either+prior
 contrast=site_dev+.4*(site-null)+prior
 def isolated(z,k):
  return a.rank(z.masked_fill(observed,-1.e4),k).long()
 sources=[direct,isolated(score,GROUPS[1]),isolated(broad,GROUPS[2]),isolated(chem,GROUPS[3]),isolated(contrast,GROUPS[4]),a.rank(broad,GROUPS[5]).long()]
 assert (chem.gather(1,sources[3])>0).all()
 ids=torch.cat(sources,1)
 features=[score,broad,null+prior,chem,mixed,r2,tpl[4].log1p()[None,:].expand_as(score),site_dev]
 x=torch.stack([t.gather(1,ids.clamp(min=0))for t in features],2)
 x[ids<0]=0.
 return ids,x
def reference():
 data=region.a.region_inputs()
 f=paths.M/'spatial/conditional.npz'
 rec=paths.verified('spatial_reference_fit');assert rec['bank']==data[-1] and rec['inputs']==[region.ASSIGN,region.GUARD,region.FPRINT]
 tpl=template_index()
 tensors={k:torch.as_tensor(v,device='cuda')for k,v in paths.read(f,'site_mu','site_sd').items()}
 return data,tpl,single_bank(data,tensors)
def gather_queries(name,reg):
 if name=='training':
  p=region.a.CLEAN/'joint/assignments.npz';assert paths.sha(p)==region.ASSIGN
  v=paths.read(p,'molecules','physical','dates')
  names=hist.history()['index'][reg['origin']]
  ind=np.searchsorted(v['molecules'],names)
  assert np.array_equal(v['molecules'][ind],names)
  fprints=np.load(region.a.R17/'prints.npy',mmap_mode='r')
  assert paths.sha(region.a.R17/'prints.npy')==region.FPRINT
  return np.arange(len(names)),fprints[names],v['physical'][ind]
 assert name in region.a.PANELS
 x=region.a.inputs(name)
 f=region.a.CLEAN.parent/('application_'+name+'.npz')
 region.a.signed(f,region.a.CLEAN.parent/'application.json')
 z=paths.read(f,'any_alias','physical');ix=np.flatnonzero(~z['any_alias'])
 assert len(ix)=={'offaxis':2951,'supported_late':45100}[name]
 return ix,x['five'],z['physical']
def direct_parts(name):
 path=hist.PRIVATE/'publication/journal/role_pharmacology.json'
 assert paths.sha(path)==DIRECT_SHA
 src=paths.load(path)
 for k,v in sorted(src['files'].items()):
  key=k.replace(chr(92),'/')
  if '/direct/'+name+'/'in key:
   p=hist.PRIVATE/key
   assert paths.sha(p)==v
   yield p
def run(name,reg,banks,probe):
 label='role_structures_'+name
 if not probe and (paths.J/(label+'.json')).is_file():paths.verified(label);return
 ix,fp,phys=gather_queries(name,reg)
 bank=torch.as_tensor(reg['bank'],device='cuda')
 root=hist.BASE/'structural'/name;proof=paths.sha(Path(__file__))
 mask=np.zeros(len(fp),bool);mask[ix]=True
 step=0;files=[];tic=time.time()
 for base in direct_parts(name):
  f=root/base.name
  v=paths.read(base,'ids','fold','origin');n=len(v['ids'])
  p=np.arange(step,step+n)
  assert np.array_equal(v['origin'],reg['origin'][p]if name=='training'else p)
  if not probe and f.exists():
   u=paths.read(f,'code','origin','mask')
   assert str(u['code'])==proof and np.array_equal(u['origin'],v['origin'])and np.array_equal(u['mask'],mask[p])
   step+=n;files.append(f);continue
  ids=np.full((n,NUM),-1,'i2')
  feat=np.zeros((n,NUM,len(FIELDS)),'f2')
  if probe:p=p[:192]
  valid=p[mask[p]]
  chem=region.a.pack_chem(fp[valid],phys[valid],'cuda')
  for b in range(0,len(valid),96):
   choose=valid[b:b+96];loc=choose-step
   direct=torch.as_tensor(v['ids'][loc],device='cuda').long()
   use=bank[torch.as_tensor(v['fold'][loc],device='cuda').long()]
   code,x=compute(chem[b:b+96],fp[choose],direct,use,*banks)
   if not b and not step:
    a,w=compute(chem[:1],fp[choose[:1]],direct[:1],use[:1],*banks)
    assert torch.equal(a,code[:1])
    torch.testing.assert_close(w,x[:1],rtol=.0001,atol=.0001)
   ids[loc]=code.short().cpu().numpy();feat[loc]=x.half().cpu().numpy()
  assert np.all(np.isfinite(feat))and np.all((ids[valid-step,0]>=0))
  if probe:
   paths.stamp(name,len(valid),ids[0,:3],ids[0,20:23]);return
  paths.save(f,ids=ids,features=feat,fold=v['fold'],origin=v['origin'],mask=mask[p],code=proof)
  files.append(f);step+=n
  if (len(files)-1)%4==0:paths.stamp(name,step,round(time.time()-tic,1))
 assert step==len(fp)
 paths.done(label,files,code=proof,recipe=DIRECT_SHA,bank=banks[0][-1],aliases=int((~mask).sum()),fields=FIELDS,groups=GROUPS,
            seconds=time.time()-tic,query=region.a.PANELS.get(name),assigned=region.ASSIGN,reference=CAL)
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.44)
 assert paths.LOCAL and paths.SCOPE=='publication'
 with torch.inference_mode():
  banks=reference();reg=hist.training_roster()
  for n in ('offaxis','supported_late','training'):run(n,reg,banks,'--probe'in sys.argv)

