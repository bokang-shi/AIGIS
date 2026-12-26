"""Recover original frozen features strictly for the common approved donor bank.

A separate, raw-resolution centred metric baseline and learned cross-study
models. No pre-proteome fitted transforms or query statistics are reused.
"""
from role_aggregate18 import *
import torch,gc,psutil,math
from threadpoolctl import threadpool_limits
PARENT=R.parent
VEC=PARENT/'phase11/2026-12-12/pursuit/molecules'
GRAPH=VEC/'CheMeleon/encoded/layer6.npy';LANG=VEC/'MoLFormer/extension/layer11.npy'
MAP=PARENT/'phase15_2026-12-19/molecular/mapping.npz'
REP=PARENT/'phase12_expansion_2026-12-16/represent/vectors'
SIGNATURE=Path(__file__).resolve().parents[1]/'fixed/reports/series_extra.json'
RAW_PIN='8d382f1cac709b335e3052dee6022b8461d7f3f859250c4278252e1028ff5c78'
ADMISSIBLE='5652e48ba6cd87047bf4e4f02370447c325e4c73e22c8384ce07214e444775ff'
WIDTH=2816;GRAPH_WIDTH=2048
def sketch(g,l):
 rng=np.random.default_rng(41771);out=[]
 for x,n,d in ((g,2048,256),(l,768,128)):
  ix=rng.permutation(n);sign=rng.choice(np.array([-1,1],dtype='f'),n)
  out.append((x[:,ix]*sign).reshape(len(x),-1,d).sum(1))
 return np.column_stack(out)
def md():
 return (round(psutil.virtual_memory().available/2**30,1),round(torch.cuda.max_memory_allocated()/2**30,1))
def chunks(rows,width=2048):
 for i in range(0,len(rows),width):yield rows[i:i+width]
def selected():
 # The common library intersects the original source keys. Never absorb
 # additional rows or their outcomes from this larger set of features.
 h=history();idx=h['key']
 assert len(idx)==len(np.unique(idx))==238471 and idx.min()>=0
 assert LOCAL and SCOPE=='publication'and sha(SIGNATURE)==RAW_PIN
 dig=load(SIGNATURE)['inputs']
 for f in (MAP,GRAPH,LANG):assert sha(f)==dig[f.name]
 z=read(MAP,'graph','language','pat')
 n=len(z['graph']);assert n==246571 and (idx<n+len(z['pat'])).all()
 m=signed_array(D/'molecule.npy',PROJ)
 def validate(rows,g,l):
  a=g.astype('f',copy=False);b=l.astype('f',copy=False)
  assert np.array_equal(sketch(a,b),m[h['index'][rows]]),(rows[:4],np.max(np.abs(sketch(a,b)-m[h['index'][rows]])))
  return rows,np.column_stack((a,b))
 for rows in chunks(np.flatnonzero(idx<n)):
  key=idx[rows]
  g=np.load(GRAPH,mmap_mode='r')[z['graph'][key]]
  l=np.load(LANG,mmap_mode='r')[z['language'][key]]
  yield validate(rows,g,l)
 t=np.flatnonzero(idx>=n);ref=z['pat'][idx[t]-n]
 for part in np.unique(ref//2048):
  f=REP/f'{part*2048:06d}.npz';assert sha(f)==dig[f.name]
  v=read(f,'index','graph','language')
  keep=ref//2048==part;j=ref[keep]-part*2048
  assert np.array_equal(v['index'][j],ref[keep])
  yield validate(t[keep],v['graph'][j],v['language'][j])
def loadraw(device='cuda'):
 h=history()
 x=torch.empty(len(h['index']),WIDTH,device=device)
 chk=np.zeros(len(x),bool)
 for rows,v in selected():
  assert not chk[rows].any() and np.isfinite(v).all()
  chk[rows]=True
  x[torch.as_tensor(rows,device=device).long()]=torch.as_tensor(v,device=device)
 assert chk.all()
 stamp('screened exact raw features',len(x),'host free, device peak',md())
 return x
def late(name,device='cuda'):
 # Only input tensors are opened here.
 p=I/'evaluation'/(name+'_features.npz')
 assert sha(p)==LATEVEC[name]
 n=PANELS_LATE[name][1];x=torch.empty(n,WIDTH,device=device)
 with np.load(p,allow_pickle=False)as f:
  assert str(f['panel_sha256'])==PANELS_LATE[name][0]
  x[:,:GRAPH_WIDTH]=torch.as_tensor(f['graph'],device=device)
  x[:,GRAPH_WIDTH:]=torch.as_tensor(f['language'],device=device)
 assert x.isfinite().all()
 return x
def centered(x,mean):
 v=[]
 for s,a in ((slice(None,GRAPH_WIDTH),.59),(slice(GRAPH_WIDTH,None),.41)):
  q=x[:,s];present=(q!=0.).any(1)
  t=torch.nn.functional.normalize(q-mean[s],dim=1)*(present[:,None]*math.sqrt(a))
  v.append(t)
 return torch.nn.functional.normalize(torch.cat(v,1),dim=1)
def transform(x,mean,mat):
 y=centered(x,mean)
 return torch.nn.functional.normalize(y@mat,dim=1)if mat is not None else y
def whitening(x,index,amount=.32):
 # Unlabelled, no evaluation vectors, no hidden-only ligands.
 m=torch.zeros(WIDTH,dtype=torch.float64,device=x.device)
 for ix in index.split(4096):m+=x[ix].sum(0,dtype=torch.float64)
 m=(m/len(index)).float()
 total=torch.zeros((WIDTH,WIDTH),dtype=torch.float64,device=x.device)
 for ids in index.split(4096):
  a=centered(x[ids],m)
  total+=(a.T@a).double()
 total/=len(index)
 w,v=np.linalg.eigh(total.cpu().numpy());floor=w.mean()*amount
 assert w.min()>-1e-8 and floor>0
 mat=((v*(w+floor)**-.5)@v.T).astype('f')
 return m,torch.as_tensor(mat,device=x.device)
def filter_registry():
 v=signed_array(PRIVATE/'publication/results/episodes/donors/reference.npz',ADMISSIBLE)
 assert np.array_equal(v['index'],history()['index'])
 r=training_roster();assert np.array_equal(r['origin'],v['origin'])
 return r,exclusions(v)
def sources():
 return dict(raw=RAW_PIN,cohort=BASIS23,episodes=ADMISSIBLE,role=ROSTER,guard=GUARD,
             loader=sha(Path(__file__)),exact=INTERVALS,late=LATEVEC)
if __name__=='__main__':
 h=history()
 for j,(i,x)in enumerate(selected()):
  if j==0 or (h['key'][i]>=246571).any():stamp(i[0],x.shape)
  if (h['key'][i]>=246571).any():break
