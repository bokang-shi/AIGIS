"""Assemble reviewed-wide donor receiver weights from clean study-side fits."""
from common_data import *
from common_pairs import model,SETTINGS
from recipient import DonorAdapter
from share.neighbour_field import DonorField
from share.receptor_field import fixed_weights,induced_weights
from share.inductive_head import encode
from share.tail_field import fit_tails
from share.transfer_gate import TransferGate
import torch,time,gc
def moments(h):
 # Compute the graph/language similarity moments only over the training library.
 # Use a streaming two-pass statistic to limit host memory on a laptop.
 total=np.zeros(384,'d');residual=total.copy()
 for j in range(0,len(h.library),8192):total+=h.raw[h.library[j:j+8192]].sum(0,dtype='f8')
 mu=total/len(h.library)
 for j in range(0,len(h.library),8192):
  x=h.raw[h.library[j:j+8192]]
  residual+=np.square(x-mu).sum(0)
 sd=np.sqrt(residual/len(h.library))
 return dict(graph_mean=mu[:256].astype('f'),graph_std=sd[:256].astype('f'),
       language_mean=mu[256:].astype('f'),language_std=sd[256:].astype('f'),dose_bias=np.asarray(0.,'f'))
def load_checked(h):
 for tag in ('pairs','field'):
  x=json.loads((h.path/(tag+'.json')).read_bytes())
  assert x['inputs'][label(h.path/'indices.npz')]['sha256']==sha(h.path/'indices.npz')
  for path,rec in x['outputs'].items():assert rec['sha256']==sha(Z/path.split('/',1)[1])
 m=read(h.path/'moments.npz');b=read(h.path/'transport.npz')
 for y in (m,b):np.testing.assert_array_equal(y['donors'],h.donors)
 return m,b
@torch.inference_mode()
def projected(h,m,raw):
 w={};code=[]
 for j in range(len(SETTINGS)):
  state=torch.load(h.path/f'pair{j}.pt',map_location='cpu',weights_only=True)
  assert state['epoch']==SETTINGS[j]['epochs'] and len(state['losses'])==state['epoch']
  net=model(j);net.load_state_dict(state['net']);net.eval()
  pack=[]
  for i in range(0,len(raw),1024):
   x=raw[i:i+1024,2].astype('f')
   r=(x-m['t_mu'])/np.maximum(m['t_std'],.08*m['t_std'].mean())
   r=r/np.linalg.norm(r,axis=1,keepdims=True).clip(1.e-8)*np.sqrt(np.float32(x.shape[1]))
   pack.append(net.encode(torch.from_numpy(r),net.protein).numpy())
  code.append(np.concatenate(pack))
  p=state['net'];enc=dict(mean=m['x_mu'],sd=m['x_std'],w_in=p['molecule.0.weight'].numpy(),bias_in=p['molecule.0.bias'].numpy(),
      norm=p['molecule.1.weight'].numpy(),bias=p['molecule.1.bias'].numpy(),w_out=p['molecule.4.weight'].numpy(),
      scale=(p['temperature'].exp().clamp(1.,80.)/len(SETTINGS)).numpy())
  w.update({f'm{j}_'+key:value for key,value in enc.items()})
 return w,np.concatenate(code,axis=2)
@torch.inference_mode()
def projection(h,a,b,adapter):
 field=DonorField(14)
 field.load_state_dict({k[6:]:torch.from_numpy(x)for k,x in b.items()if k.startswith('param_')})
 field.eval();support=(b['mass'],b['active'],b['weak'])
 n=len(a['acc']);D=adapter.D
 assert np.array_equal(D,a['legacy_to_row'][h.donors])and D.max()<n
 group=np.zeros(n,dtype='i4');meta=np.zeros((n,16),'f')
 lookup=np.full(n,-1,'i4');lookup[D]=np.arange(len(D))
 matrices=[]
 for j in range(0,n,256):
  rows=np.arange(j,min(n,j+256));_,links,route=adapter._views(rows,strip_self=True)
  learned,_=induced_weights(field,links,*support)
  seq=fixed_weights(links,h.count,'sequence');other=fixed_weights(links,h.count,'relation')
  values=np.where(route[:,None],.33*seq+.34*learned+.33*other,learned)
  m=np.flatnonzero(lookup[rows]>=0)
  values[m]=0.;values[m,lookup[rows[m]]]=1.
  assert np.all(np.isfinite(values)) and (values>=0).all()and (values.sum(1)>0).all()
  matrices.append(sp.csr_matrix(values))
  meta[rows,8]=np.sqrt((values*values).sum(1))
  meta[rows,9]=links['seq'].max(1);meta[rows,10]=links['esm'].max(1)
  group[rows]=route
 group[D]=2;meta[D,14]=h.count;meta[:,15]=group>0
 csr=sp.vstack(matrices,format='csr')
 assert (csr[D]!=sp.eye(len(D),format='csr')).nnz==0
 return csr,meta,group
def calibrate(h,w,axis):
 raw=h.raw[h.reference]
 enc=np.concatenate([encode(raw,w,f'm{i}_')for i in range(len(SETTINGS))],axis=2)
 z=np.hstack((enc[:,0],enc[:,1]))@np.hstack((w['field'],.30*w['conditional'])).T
 covered=np.zeros(z.shape,bool)
 rows=np.flatnonzero(np.isin(h.st['i'][h.tr],h.reference))
 ii=np.searchsorted(h.reference,h.st['i'][h.tr[rows]])
 tt=axis['legacy_to_row'][h.st['t'][h.tr[rows]]]
 assert np.all(tt>=0)
 covered[ii,tt]=True
 coeff=fit_tails(z,w['group'],covered)
 return np.asarray([coeff[i]for i in range(3)],'f').T
def direct(h):
 t0=time.perf_counter()
 m,b=load_checked(h)
 a=read(F/'axis.npz');raw=np.load(F/'esm.npy',mmap_mode='r')
 weights,codes=projected(h,m,raw)
 adapter=DonorAdapter(F,h.donors,check=True)
 den,meta,g=projection(h,a,b,adapter)
 d=adapter.D;del adapter
 pfam=sp.load_npz(F/'pfam.npz').astype('f')
 breadth=(pfam@pfam.T).getnnz(1)
 assert np.array_equal(g>0,(np.isin(np.arange(len(g)),d)|((pfam@pfam[d].T).getnnz(1)>0)))
 weights.update(encoders=len(SETTINGS),field=den@codes[d,0],conditional=codes[:,1],donor_response=den@codes[d,1],metadata=meta,group=g,
     donors=h.donors,library=h.library,source=h.source,lig=h.lig.astype('i4'),target=h.target.astype('i4'),label=h.y,
     axis_sha256=a['axis_sha256'],acc=a['acc'],legacy=a['t'],value=den.data,j=den.indices,indptr=den.indptr,breadth=breadth,**moments(h))
 weights.update(calibration=calibrate(h,weights,a))
 print('assembled',h.prefix,h.fold,'groups',np.bincount(g).tolist(),'seconds',round(time.perf_counter()-t0,1),flush=True)
 return weights

def build(cohort,fold):
 h=bank(cohort,fold)
 dest=h.path/'prefit.npz';receipt=h.path/'assembled.json'
 if receipt.is_file():
  t=json.loads(receipt.read_bytes())
  for p in [h.path/'indices.npz',h.path/'field.json',h.path/'pairs.json']:assert sha(p)==t['inputs'][label(p)]['sha256']
  assert sha(dest)==t['outputs'][label(dest)]['sha256']
  print('Previous assembly verified',cohort,fold,flush=True);return
 w=direct(h)
 # Inner caches exist for nested gate training. They are marked untrained and
 # cannot serve as a released receiver until the independently fitted gate is attached.
 npz(dest,**w)
 final(f'full/phase17/fits/{cohort}/{fold}/assembled',
   [W/'common_assemble.py',W/'common_pairs.py',W/'common_data.py',W/'recipient.py',*[S/'share'/(q+'.py')for q in ('receptor_field','inductive_head','tail_field','neighbour_field','pair_space')]],
   [h.path/'indices.npz',h.path/'field.json',h.path/'pairs.json',F/'axis.npz',F/'pfam.npz',F/'esm.npy',F/'transfer.json',R17/'study.npz',BANK],
   [dest],groups=np.bincount(w['group']).tolist(),status='Pre-gate features only',calibration=w['calibration'].tolist(),torch=str(torch.__version__))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('prefix',nargs='+',choices=COHORTS);p.add_argument('--fold',nargs='+',choices=FOLDS,default=FOLDS)
 args=p.parse_args()
 for cohort in args.prefix:
  for fold in args.fold:build(cohort,fold);gc.collect()

