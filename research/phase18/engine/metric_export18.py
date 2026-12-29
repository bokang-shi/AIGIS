"""Freeze the common raw-resolution donor table. Never export evaluation cases."""
from series_common18 import *
import shutil
TRACE='a5817c4dc416630129d9ef1f88e683b24133dc349bb2142f4c0461309acb7be3'
@torch.inference_mode()
def run():
 tag='metric_runtime'
 assert LOCAL and SCOPE=='publication'
 if (J/(tag+'.json')).is_file():verified(tag);return
 assert sha(J/'common_isotropic.json')==TRACE
 rec=verified('common_isotropic')
 assert rec['dependencies']==sources()
 p=M/'metric/common_isotropic/whitening_4.npz';assay=M/'episodes/assay.npz'
 assert sha(J/'role_pharmacology.json')=='8b36c62331a9909c8254930e9a2ebf55abd5a715f9037f3ddce455d7472ec195'
 assert sha(assay)==load(J/'role_pharmacology.json')['files'][str(assay.relative_to(R))]
 z=read(p);assert z['allowed'].all()
 h=history();assert np.array_equal(read(A/'date/deploy/common.npz','library')['library'],h['index'])
 q=read(assay);assert np.array_equal(q['rec'],np.flatnonzero(active_bank()))
 assert str(q['guard'])==GUARD and str(q['roster'])==ROSTER
 f=M/'metric/reference.npy';meta=f.with_suffix('.json');tmpfile=f.with_suffix('.building')
 if not f.exists():
  assert shutil.disk_usage(M).free>2**30*9
  torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.34)
  torch.backends.cuda.matmul.allow_tf32=False
  m,mat=[torch.as_tensor(z[k],device='cuda')for k in ('mean','transform')]
  x=loadraw()
  with tmpfile.open('wb')as g:
   np.lib.format.write_array_header_2_0(g,dict(descr=np.lib.format.dtype_to_descr(np.dtype('<f4')),fortran_order=False,shape=tuple(x.shape)))
   for chunk in x.split(4096):
    y=transform(chunk,m,mat)
    assert y.isfinite().all() and y.norm(dim=1).min()>.9999
    y.cpu().numpy().astype('<f',copy=False).tofile(g)
   g.flush();os.fsync(g.fileno())
  del x
  tmpfile.rename(f)
 ref=np.load(f,mmap_mode='r',allow_pickle=False)
 assert ref.shape==(len(h['index']),WIDTH)and ref.dtype==np.float32
 # Probe similarity retrieval without reading one target label.
 checks=[]
 for name in DOMAINS:
  search=O/'metric/common_isotropic'/(name+'_4.npz');m0=read(search,'index','sim','origin')
  ix=np.array([0,179,53,78,143,11,205,len(m0['origin'])-1])
  query=late(name)[torch.as_tensor(ix,device='cuda').long()]
  m,mat=[torch.as_tensor(z[k],device='cuda')for k in ('mean','transform')]
  raw=transform(query,m,mat).cpu().numpy()
  high=[];num=0
  for start in range(0,len(ref),4096):high.append(raw@ref[start:start+4096].T)
  out=np.column_stack(high)
  idx=np.argsort(-out,axis=1,kind='stable')[:,:48]
  known=m0['index'][ix]
  err=float(np.max(abs(np.take_along_axis(out,known,1)-m0['sim'][ix])))
  assert err<.00026 and (idx[:,0]==known[:,0]).all()
  recall=(idx[:,:,None]==known[:,None,:]).any(2).mean()
  assert recall>.997
  checks.append(dict(bank=name,checks=int(known.size),matched=int((idx==known).sum()),overlap=recall,error=err))
  stamp(name,checks[-1])
  del query
 desc=dict(shape=ref.shape,observations=GUARD,reference=sha(f),transform=sha(p),assay=sha(assay),source=TRACE,versions=checks,precision='float32',
   registry=sha(A/'axis.npz'),fingerprint=sha(M/'seats_material/reference.npy'))
 write(meta,desc);stamp(sha(meta),desc)
 done(tag,[f,meta],source=TRACE,script=sha(Path(__file__)),status='reference only')
if __name__=='__main__':
 with threadpool_limits(limits=2):run()
