"""Donor-only episodic transport. No test query features, panels or outcomes."""
from common_data import *
from recipient import DonorAdapter
from share.neighbour_field import DonorField
from share.receptor_field import receptor_neighbours
import torch,time,gc

def support(h,rows):
 t=h.target[rows];d=h.doc[rows];e=h.endpoint[rows];i=h.lig[rows]
 u=(d.astype('i8')*2+e)*2637+t
 j=np.unique(u,return_inverse=True)[1].ravel()
 weight=(np.bincount(j)[j]/10.)**(-.29)*np.bincount(i)[i]**(-.35)
 def mass(w):return np.bincount(t,w,minlength=len(h.donors)).astype('f')
 return weight,mass(weight),mass(weight*h.y[rows]),mass(weight*(1-h.y[rows]))
def drug(h):
 chosen=np.sort(np.random.default_rng(771).choice(h.library,24576,replace=False))
 s=h.raw[chosen];mu=s.mean(0,dtype='f8').astype('f');sd=s.std(0,dtype='f8').astype('f').clip(.0003)
 x=np.empty((len(h.library),384),'f')
 for start in range(0,len(h.library),4096):
  sl=slice(start,start+4096)
  part=(h.raw[h.library[sl]]-mu)/sd
  for cut,mag in ((slice(0,256),.8),(slice(256,None),.6)):
   v=part[:,cut]
   x[sl,cut]=mag*v/np.linalg.norm(v,axis=1,keepdims=True).clip(1.e-8)
 return x
def profile(h,rows,x):
 w,mass,active,weak=support(h,rows)
 t=h.target[rows];i=h.lig[rows];y=h.y[rows]
 def avg(weights,count):
  mat=sp.csr_matrix((weights.astype('f'),(t,i)),shape=(len(h.donors),len(h.library)))
  return (mat@x)/(count[:,None]+1.5)
 a=avg(w,mass);b=avg(w*y,active)-avg(w*(1-y),weak)
 b*=np.sqrt(np.minimum(active,weak)/(np.minimum(active,weak)+1.))[:,None]
 return torch.from_numpy(a),torch.from_numpy(b),mass,active,weak
def episode(h,j,fold,x,blocks,links,overlap):
 rows=np.flatnonzero(fold!=j)
 held=np.flatnonzero(fold==j)
 assert not np.isin(h.doc[held],h.doc[rows]).any()
 test=held[available(blocks,np.unique(h.ligand[rows]),h.ligand[held])]
 a,b,mass,yes,no=profile(h,rows,x)
 views=[]
 for family in (False,True):
  # receptor_neighbours masks sequence similarities >= 0.8. Temporarily mark
  # all disallowed edges above this cutoff before its top-48 candidate selection.
  seq=links['seq'].copy();np.fill_diagonal(seq,1.)
  if family:seq[overlap]=1.
  v,prior,valid,idx=receptor_neighbours(dict(links,seq=seq),mass,yes,no)
  rr=np.arange(len(seq))[:,None]
  assert valid.any(1).all()and not np.any(valid&(rr==idx))
  if family:assert not np.any(valid&overlap[rr,idx])
  views.append(tuple(torch.from_numpy(vv)for vv in (v,prior,valid,idx)))
 count=np.bincount(h.target[test],minlength=len(h.donors))
 prob=count**.52;prob/=prob.sum()
 return NS(rows=test[np.argsort(h.target[test])],prob=prob,count=count,offset=np.cumsum(count)-count,a=a,b=b,views=views)
def fit(h,steps=360,seed=41311):
 start=time.perf_counter()
 adapter=DonorAdapter(F,h.donors,check=True)
 _,links,_=adapter._views(adapter.D)
 p=adapter.x['pfam'][adapter.D];overlap=(p@p.T).toarray()>0
 del adapter
 rng=np.random.default_rng(seed)
 doc=np.unique(h.doc,return_inverse=True)[1].ravel()
 fold=rng.permutation(doc.max()+1)[doc]%3
 blocks=read(SC,'keys','fp','sc')
 x=drug(h);episodes=[episode(h,j,fold,x,blocks,links,overlap)for j in range(3)]
 del links,blocks
 torch.manual_seed(seed);net=DonorField(14)
 opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.025)
 schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.012,total_steps=steps,pct_start=.15)
 losses=[];nt=0
 print('field',h.prefix,h.fold,'episodes',[len(e.rows)for e in episodes],flush=True)
 for z in range(steps):
  ep=episodes[z%3];family=rng.random()<.34;nt+=int(family)
  row=rng.choice(len(h.donors),min(144,int((ep.count>0).sum())),replace=False,p=ep.prob)
  draw=rng.integers(0,ep.count[row,None],size=(len(row),4))
  take=ep.rows[(ep.offset[row,None]+draw).ravel()]
  selected=torch.arange(len(row)).repeat_interleave(4)
  q=torch.from_numpy(x[h.lig[take]])
  y=torch.from_numpy(h.y[take].astype('f'))
  v,prior,valid,idx=ep.views[int(family)];jj=idx[row]
  opt.zero_grad(set_to_none=True)
  scores=net.prototypes(v[row],prior[row],valid[row],ep.a[jj],ep.b[jj])
  loss=net.objective(q,scores,selected,y,torch.ones_like(y))
  loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step();schedule.step()
  losses.append(float(loss.detach()))
 assert len(losses)==steps and np.all(np.isfinite(losses))
 dst=h.path/'transport.npz'
 _,mass,yes,no=support(h,slice(None))
 npz(dst,loss=losses,steps=steps,seed=seed,episodic_family=nt,donors=h.donors,mass=mass,active=yes,weak=no,
     **{'param_'+k:v.detach().numpy()for k,v in net.state_dict().items()})
 secs=time.perf_counter()-start
 print(h.prefix,h.fold,'field finished',round(np.mean(losses[:30]),4),round(np.mean(losses[-30:]),4),'in',round(secs,1),'s',flush=True)
 final(f'full/phase17/fits/{h.prefix}/{h.fold}/field',[W/'common_field.py',W/'common_data.py',W/'recipient.py',S/'share/neighbour_field.py',S/'share/receptor_field.py'],
      [h.path/'indices.npz',R17/'study.npz',SC,F/'transfer.json',BANK],[dst],episodes=[len(e.rows)for e in episodes],steps=steps,seed=seed,seconds=secs,torch=str(torch.__version__))
def run(prefix):
 for fold in FOLDS:
  base=dataset(prefix,fold);path=base/'field.json'
  if path.is_file():
   r=json.loads(path.read_bytes())
   assert r['inputs'][label(base/'indices.npz')]['sha256']==sha(base/'indices.npz')
   assert r['outputs'][label(base/'transport.npz')]['sha256']==sha(base/'transport.npz')
   print('Verified previous fit',prefix,fold,flush=True);continue
  h=bank(prefix,fold);fit(h);del h;gc.collect()
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('prefix',nargs='+',choices=COHORTS)
 for name in p.parse_args().prefix:run(name)

