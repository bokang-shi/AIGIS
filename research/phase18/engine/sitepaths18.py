"""Matched-scale annotated-position and chemistry-free receptor relation experiments.

This extends LinkSpace with label-independent protein information. ESM uses the
same layer and residue count in experimental and control views. Shared terms
are only measured between proteins. No assay chemicals are joined to ChEBI.
"""
from pathrun18 import *
class SiteSpace(LinkSpace):
 def __init__(self,device='cuda',profile='site',modes=None):
  super().__init__(device,**({}if modes is None else dict(modes=modes)))
  allowed=('site','site_null','role','role_null','inventory','coverage','site_role','site_null_role','site_experimental')
  assert profile in allowed
  self.profile=profile;f=A/'full'
  def file(name):
   path=f/name;self.sources[path.relative_to(I).as_posix()]=sha(path);return path
  z=read(file('esm_sites.npz'))
  axis0=axis()
  assert np.array_equal(z['acc'],axis0['acc']) and str(axis0['axis_sha256'])==str(z['axis_sha256']) and z['layer']==33
  rows=z['row'];mask=z['mask'];assert np.array_equal(rows,np.flatnonzero(mask.any(1)))
  if profile.startswith('site') or profile in ('coverage','inventory'):
   values=np.load(file('esm_sites_control.npy' if profile.startswith('site_null')else 'esm_sites.npy'),mmap_mode='r')
   assert np.array_equal(np.any(values!=0,axis=-1),mask[rows])
   for j,tag in enumerate(z['names']):
    if profile=='site_experimental'and j!=3:continue
    selected=mask[rows,j]
    x=torch.tensor(values[selected,j],dtype=torch.float32,device=device)
    x=torch.nn.functional.normalize(x-x.mean(0),dim=1)
    present=torch.tensor(mask[:,j],device=device)
    full=torch.zeros((self.n,x.shape[1]),device=device,dtype=torch.float16)
    if profile!='coverage':full[present]=x.half()
    self.data['annotation_'+str(tag)]=('semantic',full,present)
  if profile in ('role','role_null','inventory','site_role','site_null_role'):
   h=read(file('site_roles18.npz'))
   assert np.array_equal(z['acc'],h['acc']) and str(h['key'])==str(z['context_key'])
   rng=np.random.default_rng(409351)
   for tag in h['names']:
    select=h['category'][h['col']]==tag
    row=h['row'][select];col=h['col'][select].copy()
    # Preserve interval counts and term frequencies in the shuffled control.
    if profile=='role_null':rng.shuffle(col)
    x=sparse.csr_matrix((np.ones(len(row),'f'),(row,col)),shape=(self.n,len(h['category'])))
    x.sum_duplicates();x.data.fill(1)
    # Keep terms unique to a single protein, so their coverage stays explicit.
    # They cannot create a link to another recipient.
    weight=np.log1p(self.n/(x.getnnz(0)+1)).astype('f')
    x=x.multiply(weight).tocsr()
    self.sparse['biochemistry_'+str(tag)]=x.multiply(1/np.sqrt(x.multiply(x).sum(1).A).clip(1e-7)).tocsr()
  self.identity=hashlib.sha256(json.dumps([profile,self.sources],sort_keys=True).encode()).hexdigest()

def make_config(seed,epochs,wide=True):
 kw=dict(heads=20,width=80,drop=.17,dual=.34,lr=.0013)if wide else {}
 return recipe('complete',seed,epochs=epochs,**kw)
def evaluate_profile(fit,profile,seed=91783,epochs=44,core=True):
 assert SCOPE=='publication'
 tag=f'chemistry_{profile}_wide_{seed}'
 if (J/(tag+'_'+fit+'.json')).is_file():
  assert verified(tag+'_'+fit)['config']==make_config(seed,epochs)
  return
 stamp('profile',profile,'fit',fit,seed)
 space=SiteSpace('cuda',profile);run(fit,tag,make_config(seed,epochs),core=core,source=space)
def probe():
 # Read the exact protein masks and verify cross-block composition and matching controls.
 idx=np.arange(0,20429,37);targets=np.arange(17,20429,41)
 results={}
 for variant in ('site','site_null','coverage','role','role_null','site_role'):
  bank=SiteSpace('cuda',variant,('sequence',));items=bank.matrix(idx,targets)
  assert torch.isfinite(items).all()and items.abs().max()<=1.
  # The features for a protein pair cannot depend on library companions.
  small=bank.block(idx[:66],targets[:60])
  torch.testing.assert_close(small,items[:66,:60],atol=1.e-3,rtol=1.e-3)
  results[variant]=(tuple(bank.names),items.cpu().numpy());del bank,items
 a,b,c=(results[k]for k in ('site','site_null','coverage'))
 assert a[0]==b[0]==c[0]
 for j,k in enumerate(a[0]):
  if k.startswith('semantic:annotation')and not k.endswith('_observed'):
   assert np.all(c[1][:,:,j]==0)
   assert np.any(a[1][:,:,j]!=b[1][:,:,j])
  else:
   assert np.array_equal(a[1][:,:,j],b[1][:,:,j]) and np.array_equal(a[1][:,:,j],c[1][:,:,j])
 for j,k in enumerate(results['role'][0]):
  if k.endswith('_observed'):
   assert np.array_equal(results['role'][1][:,:,j],results['role_null'][1][:,:,j])
 stamp('verified',len(idx)*len(targets),list(results))
if __name__=='__main__':
 torch.set_num_threads(TH);torch.set_float32_matmul_precision('highest')
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=91783);ap.add_argument('--epochs',type=int,default=44)
 ap.add_argument('--profile');ap.add_argument('--fit');ap.add_argument('--probe',action='store_true')
 args=ap.parse_args()
 if args.probe:probe()
 else:
  options=('site','site_null','role','role_null','site_role','coverage')
  k=SLOT-1
  evaluate_profile(args.fit or NAMES[k%3],args.profile or options[k//3],args.seed,args.epochs)
