"""Deploy the fitted modality-attention network without loading development labels at inference."""
from biomodal import *
@torch.no_grad()
def save_portable(tag,name):
 root=M/'modal'/(tag+'_'+name);nm='portable_'+tag+'_'+name
 if (J/(nm+'.json')).exists():verified(nm);return
 rec=verified(tag+'_'+name,False);p=panel(name)
 assert groupcheck(p)==rec['source_sha']
 chk=root/'model.pt';norm=O/'modal'/name/(tag+'_normalization.npz')
 for f in (chk,norm):assert rec['files'][str(f.relative_to(R))]==sha(f)
 a=torch.load(chk,weights_only=True,map_location='cpu');cfg=a['cfg']
 assert cfg==rec['cfg']and a['epoch']==cfg['epochs']
 v,mask,dims=descriptor_blocks(p,cfg['variant'])
 assert dims==a['dims']
 model=CrossModel(dims,cfg['width'],cfg['dim'],cfg['drop'])
 model.load_state_dict(a['state']);model.eval()
 G=[]
 for i in range(0,len(v),1024):
  G.append(model.protein(torch.tensor(v[i:i+1024],dtype=torch.float32),torch.tensor(mask[i:i+1024])))
 codes=torch.cat(G,1).contiguous()
 mu,scale=chemstate(p);norms=read(norm,'mean','sd')
 path=root/'deploy.pt'
 rawsave(path,dict(protocol='modal18-v1',cfg=cfg,source=rec['source_sha'],axis=str(axis()['axis_sha256']),weights=sha(chk),codes=codes,stats={k:torch.tensor(q)for k,q in norms.items()},
   query_weights={k:j for k,j in model.state_dict().items()if not k.startswith(('p.','prot.'))},mean=torch.tensor(mu),scale=torch.tensor(scale)))
 live=Portable(path,'cpu')
 rows=slice(0,48)
 if 'packed'in p:
  z=read(I/'evaluation'/(name+'_features.npz'),'graph','language')
  features=np.column_stack([z['graph'][rows],z['language'][rows]])
  bits=p['packed'][rows]
 else:
  features=graphbank(p)[p['ix'][rows]]
  bits=np.load(D/'prints.npy',mmap_mode='r')[p['ix'][rows]]
 metrics=[]
 for key,val in live.score(bits,features).items():
  f=O/'modal'/name/(tag+'_'+key+'.npz')
  assert sha(f)==rec['files'][str(f.relative_to(R))]
  ref=read(f,'order')['order'][rows]
  order=val.topk(10,dim=1).indices.cpu().numpy()
  coverage=(order[:,:,None]==ref[:,None,:]).any(2)
  metrics.append(dict(key=key,membership=float(coverage.mean()),exact=float((order==ref).mean())))
 # Archived scores used autocast. Portable float32 is separately recorded.
 stamp(name,metrics)
 assert all(m['membership']>.88 for m in metrics)
 done(nm,[path],tag=tag,panel=name,precision='float32',parity=metrics)
class Portable:
 def __init__(self,path,device='cuda',expected=None):
  if expected is not None and sha(path)!=expected:raise ValueError('Changed modality weights')
  self.path=path;self.device=device;self.sha=sha(path)
  b=torch.load(path,map_location=device,weights_only=True)
  assert b['protocol']=='modal18-v1'and b['axis']==str(axis()['axis_sha256'])
  cfg=b['cfg'];self.codes=b['codes'];self.norm=b['stats'];self.mu=b['mean'];self.scale=b['scale']
  net=CrossModel({'dummy':32},cfg['width'],cfg['dim'],cfg['drop']).to(device)
  miss,extra=net.load_state_dict(b['query_weights'],strict=False)
  assert not extra and all(k.startswith(('p.','prot.'))for k in miss)
  self.net=net.eval()
 @torch.inference_mode()
 def score(self,packed,features):
  assert packed.shape==(len(features),5,256)and features.shape[1]==2816
  bits=torch.as_tensor(packed,dtype=torch.uint8,device=self.device)
  x=torch.as_tensor(features,dtype=torch.float32,device=self.device)
  mol=self.net.molecule(bits,((x-self.mu)*self.scale).clamp(-5,5))
  a,b,w,dose=self.net.score(mol,self.codes)
  c=b*.72+dose*.44;score=a+1.25*TF.logsigmoid(c)-.12*w
  mu=self.norm['mean'];sd=self.norm['sd']
  return dict(assoc=a,measured=c,paired=score,relative=(score-mu[2])/sd[2],
      balanced=.55*(a-mu[0])/sd[0]+.35*(c-mu[1])/sd[1]+.10*score)
if __name__=='__main__':
 torch.set_num_threads(TH)
 for name in sys.argv[2:]or ('offaxis','prot0','family1','offaxis_bdb'):
  save_portable(sys.argv[1],name)
