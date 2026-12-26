"""Conditional energy calibration via class-specific reference-only transport plans."""
from conditional_fit18 import *
from torch.nn import functional as F
def mass(x,ids,partner):
 count=torch.bincount(ids,minlength=len(x)).float()
 assert (count>0).all()
 _,i,n=torch.unique(partner,return_counts=True,return_inverse=True)
 p=torch.stack([count,count**0,1./n[i].float()],1);return p/p.sum(0)
def energies(d,p):
 a,x=d;b,y=p
 score=a[:,None]+b[None]+5.5*torch.einsum('nkh,mkh->nmk',x,y)
 return torch.stack([score[:,:,0]+.5*score[:,:,1],score[:,:,0]-.5*score[:,:,1]])
def contrast(z):return z[0]-z[1]
def solve(raw,left,right,diag,wd,wt):
 # Joint log-energies C x D x T, C x U x T, C x D x U, C x U.
 # Stabilise each matrix without consulting other test entities.
 col=raw.amax(1,keepdim=True)
 row=(raw-col).amax(2,keepdim=True)
 kernel=(raw-col-row).exp()
 query_row=(left-col).amax(2)
 query_col=(right-row).amax(1)
 dview=(left-col-query_row[:,:,None]).exp()
 tview=(right-row-query_col[:,None,:]).exp().transpose(1,2).contiguous()
 residual=diag-query_row-query_col
 v=torch.ones((2,*wt.shape),device='cuda',dtype=torch.float32)
 check=torch.as_tensor(1.)
 for i in range(144):
  u=torch.bmm(kernel,v*wt).reciprocal()
  v=torch.bmm(kernel.transpose(1,2),u*wd).reciprocal()
  if i in [7,15,31,63,95,143]:
   check=(torch.bmm(kernel,v*wt)*u-1.).abs().max()
   if check.item()<.000012:break
 x=torch.bmm(dview,v*wt).log();y=torch.bmm(tview,u*wd).log()
 out=contrast(residual[:,:,None]-x-y)
 assert torch.isfinite(out).all()and float(check)<.0003,(i,check)
 return out,i+1,float(check)
def select(b,i):
 return tuple(t[i]for t in b)
def cell(z,b,k,r,q,seed,key,test):
 f=M/'crossed'/key/f'cell{k}.npz'
 h=read(f);assert np.array_equal(h['q'],q)and np.array_equal(h['r'],r)
 i=long(r);j=long(q);n=len(q)
 a=seed+k*2731+310417
 d,ld=axis(b.D,b.drug[i],a);t,lt=axis(b.T,b.protein[i],a+1)
 assert np.array_equal(ld.cpu().numpy(),h['lig_landmarks'])and np.array_equal(lt.cpu().numpy(),h['seq_landmarks'])
 net=Conditional().cuda().eval();net.load_state_dict({f:dev(h[f])for f in net.state_dict()})
 query=net(d[b.drug[j]],t[b.protein[j]],False)
 original=h['x'][:,np.flatnonzero(h['names']=='conditional_10')[0]]
 err=np.abs(query[:,1].cpu().numpy()-original)
 assert err.max()<.000025,err.max()
 d0,g=torch.unique(b.drug[i],return_inverse=True)
 t0,h0=torch.unique(b.protein[i],return_inverse=True)
 # IDs may be re-indexed or have several rows per molecule. Cluster weights
 # use a single cluster per training entity and never inspect a test row.
 def weights(x,ids,label):
  c=long(z[label][r]);a=c.new_empty(len(x));a[ids]=c
  assert torch.equal(a[ids],c)
  return mass(x,ids,a)
 wd=weights(d0,g,'dc');wt=weights(t0,h0,'tc')
 xd=net.a(d[d0]);xt=net.b(t[t0])
 qd=net.a(d[b.drug[j]]);qt=net.b(t[b.protein[j]])
 base=energies(xd,xt);left=energies(qd,xt);right=energies(xd,qt)
 diag=torch.stack([query[:,0]+.5*query[:,1],query[:,0]-.5*query[:,1]])
 score,steps,fine=solve(base,left,right,diag,wd,wt)
 num=0.
 if test:
  # A change in a class-specific unary term can be arbitrarily large.
  # It must disappear from all normalized interaction contrasts.
  shift=lambda n:4.*torch.sin(torch.arange(n*2,device='cuda').reshape(2,n)*.127)
  u,v,w,z0=map(shift,[len(d0),len(t0),n,n])
  altered,_,_=solve(base+u[:,:,None]+v[:,None],left+w[:,:,None]+v[:,None],
   right+u[:,:,None]+z0[:,None],diag+w+z0,wd,wt)
  single,_,_=solve(base,left[:,:1],right[:,:,:1],diag[:,:1],wd,wt)
  torch.testing.assert_close(score[:1],single,rtol=.000025,atol=.00004)
  num=(score-altered).abs().max().item()
  assert num<.00025,num
 y=query[:,1]
 row=contrast(left)@wt[:,0];col=wd[:,0]@contrast(right)
 overall=wd[:,0]@(contrast(base)@wt[:,0])
 linear=y-row-col+overall
 row0=contrast(torch.logsumexp(left+wt[:,0].log(),2))
 col0=contrast(torch.logsumexp(right+wd[:,0].log()[None,:,None],1))
 values=dict(raw=y,marginal=row+col-overall,arithmetic=linear,chemical=y-row,receptor=y-col,
   measured_row=y-row0,measured_column=y-col0,conditional=y-row0-col0,baseline_mass=query[:,0],
   plan=score[:,0],uniform=score[:,1],cluster=score[:,2],centred_mixture=.5*(linear+score[:,0]),
   raw_residual=y-score[:,0],partial=y-.5*(row0+col0))
 assert all(v.isfinite().all()for v in values.values())
 return {a:t.cpu().numpy()for a,t in values.items()},dict(cell=k,train=len(r),test=n,chemistry=len(d0),
    receivers=len(t0),error=float(err.max()),iterations=steps,residual=fine,perturbation=num)
@torch.inference_mode()
def run_slot(slot,probe=False):
 name,seed=choose(slot)
 key='conditional_'+name+'_'+str(seed);tag='transport_'+name+'_'+str(seed)
 contract={s:sha(ROOT/s)for s in ('transport18.py','TRANSPORT.md','conditional_fit18.py','bridge_context18.py','split18.py')}
 if not probe and (J/(tag+'.json')).exists():
  current=verified(tag);assert current['contract']==contract;return
 ref=verified(key);z,digest=inputs(name,seed);assert ref['source']==digest and ref['seed']==seed
 assert all(ref['config']['files'][k]==contract[k]for k in ('conditional_fit18.py','bridge_context18.py','split18.py'))
 b=bundle(z,name)
 acc={};check=[];start=time.time()
 for k,r,q in cells(z,seed):
  v,c=cell(z,b,k,r,q,seed,key,k==0 or probe);check.append(c)
  if probe:stamp('replay',name,seed,c);return
  for f,u in v.items():
   if f not in acc:acc[f]=np.full(len(z['y']),np.nan)
   acc[f][q]=u
 assert len(check)==16 and all(np.isfinite(x).all()for x in acc.values())
 values=dict(primary=z['primary'],**acc)
 for k,h in acc.items():values['add_'+k]=z['primary']+.35*h
 report(z,tag,values,list(values),{},[],source=digest,seed=seed,origin=sha(J/(key+'.json')),contract=contract,
      seconds=time.time()-start,cells=check)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--slots',nargs='+',type=int,default=[SLOT])
 p.add_argument('--probe',action='store_true');a=p.parse_args()
 assert SCOPE=='publication'and LOCAL
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.55);torch.backends.cuda.matmul.allow_tf32=False
 for slot in a.slots:run_slot(slot,a.probe)
