"""Full donor search with five binary chemical fingerprints. Runtime memory scales with one block."""
from panel18 import *
import torch
@torch.no_grad()
def search(p,device,k=192):
 a,b=five(p)
 ref=groupcheck(p)
 out=O/'ligands'/p['name'];out.mkdir(parents=True,exist_ok=True)
 free,total=torch.cuda.mem_get_info()
 block=(512 if free>30e9 else 192)
 stamp('GPU',torch.cuda.get_device_name(),free,total,len(a),len(b),block)
 def expand(z):
  # The bit ordering inside each byte does not change binary intersections.
  u=torch.as_tensor(z,device=device);sh=torch.arange(8,device=device,dtype=torch.uint8)
  g=((u[...,None]>>sh)&1).view(len(u),5,2048).transpose(0,1).contiguous().half()
  return g,g.sum(-1,dtype=torch.float32)
 X=torch.empty((5,len(a),2048),device=device,dtype=torch.float16)
 nX=torch.empty((5,len(a)),device=device,dtype=torch.float32)
 for s in range(0,len(a),4096):X[:,s:s+4096],nX[:,s:s+4096]=expand(a[s:s+4096])
 assert (nX.sum(0)>0).all()
 n=len(b);files=[]
 for row in range(0,n,4096):
  path=out/f'b{row:06d}.npz'
  if path.exists():
   with np.load(path)as z:
    assert str(z['ref'])==ref and z['index'].shape==(min(n-row,4096),2,k)
   files.append(path);continue
  indices=[];scores=[];views=[]
  for s in range(row,min(n,row+4096),block):
   end=min(s+block,row+4096,n);Y,nY=expand(b[s:end]);avg=maximum=first=None
   for j in range(5):
    ab=(Y[j]@X[j].T).float()
    v=ab/(nX[j][None,:]+nY[j][:,None]-ab).clamp_min_(1)
    if j==0:avg=v.clone();maximum=v;first=v
    else:avg+=v;maximum=torch.maximum(maximum,v)
   avg*=.2
   # Deterministic top-k ties follow PyTorch device order and are frozen in the cached result.
   choices=torch.stack((avg,.45*first+.30*maximum+.25*avg))
   score,idx=choices.topk(k,dim=-1)
   idx=idx.transpose(0,1).contiguous()
   uniques=idx.flatten(1);uv=[]
   for j in range(5):
    zz=torch.gather((Y[j]@X[j].T).float(),1,uniques)
    uv.append(zz/(nY[j,:,None]+nX[j][uniques]-zz).clamp_min_(1))
   kept=torch.stack(uv,dim=-1).view(len(idx),2,k,5)
   assert torch.isfinite(kept).all() and torch.allclose(kept[:,0].mean(2),score[0],atol=1e-6)
   if s==0:
    pick=idx[0,0,:min(k,12)].cpu().numpy()
    aa=np.unpackbits(a[pick],axis=2);bb=np.unpackbits(b[:1],axis=2)
    val=(aa&bb).sum(2)/(aa|bb).sum(2).clip(1)
    np.testing.assert_allclose(kept[0,0,:len(pick)].cpu().numpy(),val,atol=2e-6)
   views.append(kept.half().cpu().numpy());indices.append(idx.int().cpu().numpy());scores.append(score.transpose(0,1).cpu().numpy())
   del choices,first,maximum,v,avg,ab
  save(path,ref=ref,index=np.concatenate(indices),sim=np.concatenate(scores),views=np.concatenate(views))
  files.append(path);stamp('wrote',path.name,'n',n)
 r=F/('ligands_'+p['name']+'.json')
 write(r,dict(**summary(p),torch=torch.__version__,gpu=torch.cuda.get_device_name(),vram_peak=torch.cuda.max_memory_allocated(),k=k,checked=True,views=['r2','feat','path','pairs','torsion']))
 done('ligands_'+p['name'],[r]+files,**summary(p))
if __name__=='__main__':
 assert torch.cuda.is_available()
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 if sys.argv[1:]==['--dated']:
  assert SCOPE=='publication'
  groups=(('offaxis','offaxis_c34_clean','offaxis_natural'),('prot0',),('family1',),('offaxis_bdb',))
  names=groups[SLOT-1]
 else:names=sys.argv[1:]or [['prot0'],['family1'],['offaxis','offaxis_natural']][SLOT-1]
 for name in names:
  p=panel(name);stamp(summary(p));search(p,'cuda')
