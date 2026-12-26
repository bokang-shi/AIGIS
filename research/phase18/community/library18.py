"""Joint chemical neighbourhoods. No assay signs, dates or identifiers as model inputs."""
from paths18 import *
import torch
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'evaluation'),str(H.parent/'renewal')]
from joint_broad_identity18 import canonical
import joint_broad_service18 as base
import roster18 as ro
DEPTH=12
N=20429
DEST=R/'community'
PLAN=sha(H/'PLAN.md')
WEIGHTS=(.36,.18,.18,.14,.14)
GRAPHS=('circle','blend','sham')
def tokens(*arrays):
 # Only distinguishes ties in all identities and five chemical views.
 # Never mix in sample identifiers or assay outcomes.
 return np.array([hashlib.sha256(b''.join(x.tobytes()for x in row)).digest()for row in zip(*arrays)],dtype='V32')
def build(fp,raw,neutral,token,device='cuda',chunk=384):
 n=len(fp);s=np.argsort(token,kind='stable')
 ids,block,_=canonical(fp[s],raw[s],neutral[s]);rep=s[ids]
 group=np.zeros_like(block);group[s]=block
 k=min(DEPTH,len(rep)-1)
 out={}
 for key in GRAPHS:
  out[key]=np.full((n,DEPTH),-1,'i4');out[key+'_sim']=np.zeros((n,DEPTH,2),'f')
 if not k:return out
 kind=torch.float16 if device=='cuda'else torch.float32
 bits=torch.as_tensor(np.unpackbits(fp,axis=2),device=device,dtype=kind)
 fixed=bits[torch.as_tensor(rep,device=device)].contiguous()
 count=bits.sum(2,dtype=torch.float32);size=count[torch.as_tensor(rep,device=device)]
 rng=np.random.default_rng(607512)
 # Validate a broken-association control. Reassign a whole peer's nomination
 # within the same folded library, preserving the binned molecular complexity.
 inverse=np.arange(len(rep))
 cells=np.array_split(np.lexsort((rng.random(len(rep)),size[:,0].cpu().numpy())),max(1,len(rep)//96))
 for block in cells:
  if len(block)<2:continue
  seq=rng.permutation(block);inverse[seq]=np.roll(seq,1)
 assert (inverse!=np.arange(len(rep))).all()
 for start in range(0,n,chunk):
  sl=slice(start,min(start+chunk,n));q=bits[sl]
  total=None
  for j,w in enumerate(WEIGHTS):
   cross=(q[:,j]@fixed[:,j].T).float()
   sim=cross/(count[sl,j,None]+size[None,:,j]-cross).clamp_min(1.)
   if not j:circle=sim;total=w*sim
   else:total.add_(sim,alpha=w)
  g=torch.as_tensor(group[sl],device=device,dtype=torch.long)
  r=torch.arange(len(q),device=device)
  for key,score in [('circle',circle),('blend',.42*circle+.58*total)]:
   z=score.clone();z[r,g]=-1.
   ix=torch.argsort(z,dim=1,stable=True,descending=True)[:,:k]
   edge=torch.stack([circle.gather(1,ix),total.gather(1,ix)],2).cpu().numpy()
   p=ix.cpu().numpy()
   out[key][sl,:k]=rep[p]
   out[key+'_sim'][sl,:k]=edge
   if key=='blend':
    reassigned=inverse[p]
    # Swap an accidental own assignment with a different legal nominee.
    a,b=np.where(reassigned==group[sl,None])
    if len(a):
     for i,j in zip(a,b):
      for h in (np.arange(len(rep))+int(p[i,j]))%len(rep):
       if h!=group[start+i] and h not in reassigned[i]:
        reassigned[i,j]=h;break
      else:raise ValueError('No legal representative')
    out['sham'][sl,:k]=rep[reassigned]
    out['sham_sim'][sl,:k]=edge
 for key in GRAPHS:
  z=out[key][:,:k]
  assert (group[z]!=group[:,None]).all()and (np.diff(np.sort(z,1),axis=1)>0).all()
 return out
def inputs():
 h=ro.expect('history')
 q=read(ro.ROOT/'queries.npz','packed','row','fold','group','slate')
 tl=read(A/'forward_union/chronology.npz','train','test','arm','origin')
 order=q['row']
 assert np.array_equal(order,np.r_[np.flatnonzero(tl['train']),np.flatnonzero(tl['test'])])
 raw=np.empty((len(order),2),'U14')
 for key,pin in h['panels'].items():
  at=tl['arm'][order]==(key=='offaxis');ix=tl['origin'][order[at]]
  source=I/'evaluation'/(key+'.npz')
  assert sha(source)==pin
  u=read(source,'five','conn','neutral')
  np.testing.assert_array_equal(u['five'][ix],q['packed'][at])
  for i,f in enumerate(('conn','neutral')):raw[at,i]=u[f][ix].astype('U')
 return q,raw
def main():
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 torch.set_num_threads(2);torch.set_grad_enabled(False)
 q,raw=inputs();fp=q['packed']
 ro.expect('screen')
 u=read(ro.ROOT/'neighbour.npz','real_id','real_feature')
 for k in ('early','recent'):verified('residual_measure_'+k)
 token=tokens(q['slate'],u['real_id'],u['real_feature'],*[read(R/'residual'/(k+'.npz'),'x')['x'][:,:,:9]for k in ('early','recent')])
 output={};summary=[]
 n=len(fp)
 for f in [0,1,2,3,4,5,6,-1]:
  ix=np.flatnonzero(q['fold']==f)
  x=fp[ix];u,v=raw[ix,0],raw[ix,1]
  tk=token[ix];data=build(x,u,v,tk)
  if f==0:
   s=np.argsort(tk,kind='stable')
   other=base.search(x[s],u[s],v[s])
   np.testing.assert_array_equal(s[other[0]],data['circle'][s])
   np.testing.assert_allclose(other[1],data['circle_sim'][s,:,0],rtol=0.,atol=1e-7)
   r=np.random.default_rng(68131).permutation(len(ix));a=build(x[r],u[r],v[r],tk[r],chunk=165)
   for key in GRAPHS:
    # Canonical representatives of identical records may change row address.
    left=data[key][r];right=r[a[key]]
    change=left!=right
    for val in (x,u,v,tk,q['slate'][ix]):
     np.testing.assert_array_equal(val[left[change]],val[right[change]])
    np.testing.assert_array_equal(data[key+'_sim'][r],a[key+'_sim'])
   assert (build(x[:1],u[:1],v[:1],tk[:1])['circle']==-1).all()
  for key in GRAPHS:
   for tag in [key,key+'_sim']:
    a=data[tag]if tag!=key else ix[data[key]].astype('i4')
    if tag not in output:output[tag]=np.zeros((n,*a.shape[1:]),dtype=a.dtype)
    output[tag][ix]=a
   assert np.all(q['fold'][output[key][ix]]==f)
   amount=(data[key+'_sim'][:,:,0]>.33).sum(1)
   summary.append(dict(graph=key,fold=f,n=len(ix),linked=int((amount>0).sum()),links=int(amount.sum())))
  stamp(summary[-2])
 a=DEST/'library.npz';ro.compressed(a,row=q['row'],**output)
 done('community_edges',[a],code=sha(Path(__file__)),plan=PLAN,history=sha(ro.mark('history')),facts=summary,
      canonical=sha(H.parent/'evaluation/joint_broad_identity18.py'),old=sha(Path(base.__file__)))
if __name__=='__main__':
 with threadpool_limits(2):main()
