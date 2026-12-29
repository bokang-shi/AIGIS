"""Cold retrieval with aligned backbone contacts and comparably measured controls.

Raw score transforms are pointwise. Recipient/donor moments never include
held donor columns in a new bank. No experimental label enters these maps.
"""
from sitepaths18 import *
ALG={
 'native':('sequence','whole','contact'),
 'random':('sequence','whole','random'),
 'permutation':('sequence','whole','order'),
 'matched':('sequence','whole','sequence'),
 'observed':('sequence','whole'),
 'contacts':('contact',),
 'both':('sequence','whole','contact'),
 'both_control':('sequence','whole','random'),
 'all_sites':('sequence','whole','contact'),
 'all_random':('sequence','whole','random'),'all_order':('sequence','whole','order'),
 'all_sequence':('sequence','whole','sequence')}
class AlignSpace(SiteSpace):
 def __init__(self,fit,profile='native',device='cuda',modes=None):
  self.system=profile
  if profile in ('both','both_control')or profile.startswith('all_'):
   super().__init__(device,'site_null'if profile=='both_control'else ('site_role'if profile.startswith('all_')else 'site'),modes=modes)
  else:
   LinkSpace.__init__(self,device,**({}if modes is None else dict(modes=modes)))
  path=A/'geometry/align/links.npz'
  expected='79e7ca48cf0943922f370a1c066628a3aa8bd7db5d0815d6f9d4f1c0bde3df16'
  assert sha(path)==expected
  self.sources[path.relative_to(I).as_posix()]=expected
  self.identity=hashlib.sha256(json.dumps([profile,self.sources],sort_keys=True).encode()).hexdigest()
  z=read(path,'acc','axis_sha256','donor_row','donor_t','pair_ok','bank_mask','bank_names')
  reg=axis()
  assert np.array_equal(z['acc'],reg['acc'])and str(z['axis_sha256'])==str(reg['axis_sha256'])
  assert np.array_equal(reg['t'][z['donor_row']],z['donor_t'])
  include=z['bank_mask'][list(z['bank_names']).index(fit)].astype(bool)
  d=z['donor_row'][include]
  assert np.array_equal(np.sort(d),np.unique(selected(fit)[0]['target']))
  self.permitted=np.full(self.n,-1,'i4');self.permitted[d]=np.arange(len(d))
  self.align={}
  mask=np.ascontiguousarray(z['pair_ok'][:,include].T)
  self.align['available']=torch.as_tensor(mask,device=device,dtype=torch.float16)
  for name in dict.fromkeys(ALG[profile]):
   data=read(path,name)[name][:,include].T.copy(order='C')
   assert np.isfinite(data).all()and np.all(data[~mask]==0)
   self.align[name]=torch.as_tensor(data,device=device,dtype=torch.float16)
  self.original=None
 @torch.no_grad()
 def block(self,ix,jx):
  self.names=self.original
  v=LinkSpace.block(self,ix,jx)
  self.original=self.names
  take=self.permitted[ix]
  if (take<0).any():raise ValueError('Ineligible alignment donor')
  i=torch.as_tensor(take,device=self.dev,dtype=torch.long)
  j=torch.as_tensor(jx,device=self.dev,dtype=torch.long)
  at=lambda k:self.align[k][i[:,None],j[None,:]]
  extra=[at('available')];keys=['frame:affine_available']
  for q,k in enumerate(ALG[self.system]):
   raw=at(k).float()
   # Include a bounded, smoothly transformed score and a high-similarity hinge.
   # 6.9 was fixed by shuffled alignment diagnostics, without interaction labels.
   extra.extend([torch.asinh(raw*.45).half(),((raw-6.9).clamp(0,10)/5).half()])
   keys.extend(['frame:affine_'+str(q)+'_'+k,'frame:strong_'+str(q)+'_'+k])
  self.names=[*self.original,*keys]
  return torch.cat([v,torch.stack(extra,dim=2)],2)
def probe(fit,device='cuda'):
 p=selected(fit)[0];d=np.unique(p['target']);g=np.arange(0,p['n'],79)
 u=d[::7]
 base=None
 for profile in ['native','random','permutation','matched','both','both_control','all_sites']:
  m=AlignSpace(fit,profile,device,('sequence',));b=m.block(u,g)
  assert torch.isfinite(b).all()and len(m.names)==b.shape[-1]
  a=m.block(u[:64],g[:40])
  torch.testing.assert_close(a,b[:64,:40],atol=.001,rtol=.001)
  if base is None:base=b[:,:,-7:-2].clone()
  else:assert torch.equal(base,b[:,:,-7:-2])
  invalid=np.flatnonzero(m.permitted<0)
  try:m.block(invalid[:1],g[:1])
  except ValueError:pass
  else:raise ValueError('Missing training guard')
  stamp(fit,profile,tuple(b.shape),int((b[:,:,-1]>0).sum().item()));del m
def main():
 assert SCOPE=='publication'
 parser=argparse.ArgumentParser()
 parser.add_argument('--fit');parser.add_argument('--profile',choices=list(ALG))
 parser.add_argument('--seed',type=int,default=91783);parser.add_argument('--epochs',type=int,default=44)
 parser.add_argument('--probe',action='store_true')
 opts=parser.parse_args();torch.set_num_threads(TH);torch.set_float32_matmul_precision('highest')
 key=SLOT-1;fit=opts.fit or NAMES[key%3];tag=opts.profile or list(ALG)[key//3]
 if opts.probe:return probe(fit)
 model=AlignSpace(fit,tag)
 spec=make_config(opts.seed,opts.epochs)
 run(fit,'aligned_'+tag+'_wide_'+str(opts.seed),spec,core=True,source=model)
if __name__=='__main__':main()
