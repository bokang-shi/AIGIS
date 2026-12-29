"""Reference-based calibration of structure scores on the two eligible panels.

Freeze a background from 16,384 historical molecules, without outcome fields.
Ask which predicted sites are unusually compatible with this compound, allowing
for different receptor baselines, promiscuity and broad chemistry preferences.
"""
from pathlib import Path
import os,sys,time,math,collections
import numpy as np,torch
import paths18 as out
import sys
ROOT=Path(__file__).resolve().parents[1]
TC=ROOT/'registry/geometry/contact23'
sys.path.insert(0,str(TC))
import alternate as a
ASSIGN='8eaa19b4600c4dbe01a35fb4d7cdd144326c9e962c01f267e50ef15665f8f441'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
FPRINT='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
ORDER=('site','max_site','null')
D='cuda';N=20429;SEED=821214;COUNT=16384
def desc(phys,fp):
 return np.column_stack([phys,np.unpackbits(fp,axis=2).sum(2)]).astype('f')
def historical():
 f=a.CLEAN/'joint/assignments.npz'
 assert out.sha(f)==ASSIGN and out.sha(a.R17/'prints.npy')==FPRINT
 z=out.read(f,'molecules','physical','dates','axis_sha256')
 assert str(z['dates'])==GUARD and str(z['axis_sha256'])==a.SHA
 sel=np.random.default_rng(SEED).choice(len(z['molecules']),COUNT,replace=False)
 fp=np.load(a.R17/'prints.npy',mmap_mode='r')[z['molecules'][sel]]
 phys=z['physical'][sel]
 assert len(np.unique(z['molecules']))==len(z['molecules'])==235740
 return a.pack_chem(fp,phys,D),torch.as_tensor(desc(phys,fp),device=D)
def external(name):
 assert name in ('offaxis','supported_late')
 ix,x=a.late(name);f=a.CLEAN.parent/('application_'+name+'.npz')
 z=out.read(f,'physical','any_alias');assert not z['any_alias'][ix].any()
 v=out.read(out.I/'evaluation'/(name+'.npz'),'five')
 return ix,x,torch.as_tensor(desc(z['physical'][ix],v['five'][ix]),device=D)
def spatial(x,data):
 models,reps,prior,live,rows,_=data
 cnt=torch.bincount(rows,minlength=N)
 def proj(arm):return arm[0].ligand(a.apply_params(x,arm[1][0]))
 stack=collections.defaultdict(list)
 for (base,delta,whole),bank in zip(models,reps):
  query=proj(base);backup=proj(whole)@bank['global'].T*16.
  def pool(tag):
   site=(query@bank[tag].T).reshape(len(x),N,4)*16.
   return torch.where(live[None],torch.logsumexp(site+prior,2),backup)
  raw=pool('site')
  power=(query@bank['actual'].T*16.).exp()
  val=power.new_zeros((len(x),N)).index_add_(1,rows,power)
  measured=(val/cnt.clamp_min(1)[None,:]).clamp_min(1.e-12).log()
  stack['site'].append(raw);stack['max_site'].append(torch.maximum(raw,measured));stack['null'].append(pool('null'))
 return {k:torch.stack(v).mean(0)for k,v in stack.items()}
def nuisance(p):
 # Remove coarse chemical biases. The only inputs are physical properties
 # and fingerprint counts, excluding names, studies or annotation indicators.
 return torch.asinh(p)
def norm(x,u,s):return ((x-u)/s).clip(-5.,5.)
def fit(data):
 tic=time.time();x,phys=historical();block=96;info={}
 m=nuisance(phys);sd,mu=torch.std_mean(m,0,correction=0);sd=sd.clamp_min(.035);m=norm(m,mu,sd)
 m=torch.cat((m,(m*m-1.).clip(-1.,6.)),dim=1)
 white=torch.linalg.solve(m.T@m+len(x)*.075*torch.eye(m.shape[1],device=D),m.T)
 info['mean']=mu;info['std']=sd
 # Stack in half precision to allow calibration on a small local accelerator.
 history={k:torch.empty((len(x),N),device=D,dtype=torch.float16)for k in ORDER}
 for i in range(0,len(x),block):
  vals=spatial(x[i:i+block],data)
  for key in ORDER:history[key][i:i+block]=vals[key]
  if i%4032==0:out.stamp('spatial background',i,round(time.time()-tic,1))
 for key in ORDER:
  y=history.pop(key)
  values=collections.defaultdict(list)
  for j in range(0,N,768):
   z=y[:,j:j+768].float()
   sigma,center=torch.std_mean(z,0,correction=0)
   model=white@(z-center)
   residual=z-center-m@model
   s2=torch.std(residual,0,correction=0)
   tail=z.topk(128,dim=0).values
   for k,v in dict(mu=center,sd=sigma,model=model,scale=s2,tail=tail[63],extreme=tail[7]).items():
    values[k].append(v)
  for name,ls in values.items():info[key+'_'+name]=torch.cat(ls,dim=-1)
  # Broad target directions learned only from a fixed historical subsample.
  # Remove shared variations from unrelated receptors, retaining local residuals.
  z=(y[::8].float()-info[key+'_mu'])/info[key+'_sd'].clamp_min(.65)
  torch.manual_seed(SEED)
  u,s,v=torch.pca_lowrank(z,q=48,center=False,niter=3)
  info[key+'_directions']=v
  del y,z
 assert all(torch.isfinite(x).all()for x in info.values())
 out.stamp('fitted',len(info),round(time.time()-tic,2),'GiB',torch.cuda.max_memory_allocated()/2**30)
 return info
def transform(values,phys,fit):
 p=norm(nuisance(phys),fit['mean'],fit['std']);p=torch.cat((p,(p*p-1.).clip(-1.,6.)),dim=1)
 for label,raw in values.items():
  get=lambda k:fit[label+'_'+k]
  center=raw-get('mu');z=center/get('sd').clamp_min(.65)
  partial=(center-p@get('model'))/get('scale').clamp_min(.6)
  tail=(raw-get('tail'))/(get('extreme')-get('tail')).clamp_min(.38)
  direc=get('directions');zlow=z@direc
  yield label+'_base',raw
  yield label+'_surprise',z
  yield label+'_specific',partial
  yield label+'_tail',tail
  yield label+'_deflate',z-.80*(zlow[:,:8]@direc[:,:8].T)
  yield label+'_local',z-.88*(zlow@direc.T)
  yield label+'_mixed',.42*raw+.49*z+.54*partial


@torch.inference_mode()
def run(requested):
 assert out.LOCAL and out.SCOPE=='publication'
 torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
 torch.cuda.set_per_process_memory_fraction(.45)
 data=a.region_inputs()
 h=out.M/'spatial/conditional.npz'
 if not (out.J/'spatial_reference_fit.json').is_file():
  info=fit(data)
  out.save(h,**{k:v.cpu().numpy()for k,v in info.items()})
  out.done('spatial_reference_fit',[h],seed=SEED,subset=COUNT,inputs=[ASSIGN,GUARD,FPRINT],bank=data[-1],
   code=out.sha(Path(__file__)),features=out.sha(TC/'alternate.py'),torch=str(torch.__version__))
 rec=out.verified('spatial_reference_fit');assert rec['bank']==data[-1]and rec['inputs']==[ASSIGN,GUARD,FPRINT]
 info={k:torch.as_tensor(v,device=D)for k,v in out.read(h).items()}
 tagged=torch.bincount(data[4],minlength=N)>0
 assert int(tagged.sum())==1412
 mask=torch.as_tensor(out.read(a.DEPL/'common.npz','group')['group']==2,device=D)
 prior=tagged.float()*math.log(float(N-1412)/1412.)
 for name in requested:
  label='spatial_reference_'+name
  if (out.J/(label+'.json')).is_file():out.verified(label);continue
  ix,x,p=external(name);save=collections.defaultdict(list);tic=time.time()
  for start in range(0,len(x),96):
   part=slice(start,start+96);raw=spatial(x[part],data)
   if not start:
    unit=dict(transform(spatial(x[:1],data),p[:1],info))
    ref=out.read(a.LOCAL/(name+'_coverage.npz'),'query_origin','site_all','max_site_all')
    assert np.array_equal(ref['query_origin'],ix)
   for key,y in transform(raw,p[part],info):
    if not start:
     assert (y[:1]-unit[key]).abs().max().item()<.00021
    score=y+prior
    k=12 if name=='supported_late'else 64
    all_ids=a.rank(score,12)
    held=a.rank(score.masked_fill(mask[None],-1.e4),k)
    if key in ('site_base','max_site_base'):
     equals=(all_ids[:,:10].cpu().numpy()==ref[key[:-5]+'_all'][part,:10])
     if not equals.all():assert (equals==False).sum()<=3
    for suffix,t in [('_all',all_ids),('_u',held),('_value',score.gather(1,held[:,:8].long()))]:
     save[key+suffix].append(t.cpu().numpy())
   if start%9600==0:out.stamp(name,start,round(time.time()-tic,1))
  z={k:np.concatenate(v)for k,v in save.items()}
  f=out.O/'spatial_reference'/(name+'.npz')
  out.save(f,query_origin=ix,query=a.PANELS[name],axis=a.SHA,**z)
  out.done(label,[f],bank=data[-1],fit=out.sha(h),source=a.PANELS[name],rule='same prior across calibrated scores',
           code=out.sha(Path(__file__)),seconds=time.time()-tic)
if __name__=='__main__':run(sys.argv[1:] or ['offaxis','supported_late'])

