"""Historical counterfactuals for receptor admission.

One-publication training molecules only. Exclude every ligand from that
publication, the same scaffold or connectivity, and fingerprint aliases
before searching. No assessment molecule or outcome participates.
"""
from ligand_context18 import *
from context_search18 import unpack
import argparse
ASSIGN='8eaa19b4600c4dbe01a35fb4d7cdd144326c9e962c01f267e50ef15665f8f441'
SRCX=PRIVATE/'registry/geometry/contact23/verified/joint/assignments.npz'
def make_index():
 h=history()
 keys=signed_array(I/'evaluation/donor_keys.npz',KEYS23)
 z=signed_array(SRCX,ASSIGN,['dates','molecules'])
 assert str(z['dates'])==GUARD
 whose=np.searchsorted(h['index'],z['molecules'])
 assert np.array_equal(h['index'][whose],z['molecules'])
 # Only queries in the existing structure alias screen and with one source.
 dy=np.unique(np.column_stack([h['x'],h['doc']]),axis=0)
 single=np.bincount(dy[:,0],minlength=len(h['index']))==1
 link=np.full(len(single),-1,'i4');link[dy[:,0]]=dy[:,1]
 origin=np.sort(whose[single[whose]])
 assert len(np.unique(origin))==len(origin) and len(origin)>210000
 assert np.all(link[origin]>=0)
 code={k:np.unique(x[h['key']],return_inverse=True)[1].reshape(-1).astype('i4')for k,x in keys.items()}
 _,conn=np.unique(np.r_[keys['conn'][h['key']],keys['neutral'][h['key']]],return_inverse=True)
 code['conn'],code['neutral']=np.split(conn.ravel().astype('i4'),2)
 return dict(index=h['index'],origin=origin.astype('i4'),doc=link,edges=dy,**code)
def exclusions(d):
 def adjacency(ident,values):
  order=ident.argsort(kind='stable')
  start=np.r_[0,np.bincount(ident).cumsum()]
  return values[order],start
 blocks=[(d['doc'],*adjacency(d['edges'][:,1],d['edges'][:,0]))]
 for query,reference in [('scaffold','scaffold'),('hfp','hfp'),('neutral','neutral'),('conn','conn'),('neutral','conn'),('conn','neutral')]:
  v,ptr=adjacency(d[reference],np.arange(len(d[reference]),dtype='i4'))
  ptr=np.pad(ptr,(0,max(0,int(d[query].max())+2-len(ptr))),constant_values=ptr[-1])
  blocks.append((d[query],v,ptr))
 def make(rows):
  left=[];right=[]
  for key,values,ptr in blocks:
   ids=key[rows];start=ptr[ids];size=ptr[ids+1]-start
   i=np.repeat(np.arange(len(rows),dtype='i4'),size)
   j=np.arange(len(i))+np.repeat(start-np.r_[0,np.cumsum(size)[:-1]],size)
   left.append(i);right.append(values[j])
  return np.concatenate(left),np.concatenate(right)
 return make
def verify_part(reg,loc,near,block):
 assert near.shape==(len(loc),128)
 assert (near>=0).all()and (near<len(reg['index'])).all()
 a,b=block(loc)
 assert not np.isin(a.astype('i8')*len(reg['index'])+b,
   (np.arange(len(loc),dtype='i8')[:,None]*len(reg['index'])+near).ravel()).any()
 assert (np.diff(np.sort(near,axis=1),axis=1)>0).all()
@torch.inference_mode()
def run(probe=False):
 assert SCOPE=='publication'
 tag='episodes_donors'
 if not probe and (J/(tag+'.json')).is_file():verified(tag);return
 code=sha(Path(__file__));t=time.time();reg=make_index();block=exclusions(reg)
 origin=reg['origin'];root=O/'episodes/donors';h=history()
 fp=signed_array(D/'prints.npy',FPRINT)[reg['index']]
 stamp('disjoint input roster',len(origin),'basis',len(fp))
 idx=origin[:97];aa,bb=block(idx)
 assert np.isin(idx,bb).all()
 dev='cuda'
 torch.cuda.set_per_process_memory_fraction(.55)
 x=torch.empty((5,len(fp),2048),device=dev,dtype=torch.float16)
 pop=torch.empty((5,len(fp)),device=dev)
 for i in range(0,len(fp),3072):
  x[:,i:i+3072],pop[:,i:i+3072]=unpack(torch.as_tensor(fp[i:i+3072],device=dev))
 assert pop.sum(0).min()>0
 def search(loc):
  q=torch.as_tensor(loc,device=dev).long()
  total=None
  for j in range(5):
   ab=(x[j][q]@x[j].T).float()
   sim=ab/(pop[j,q,None]+pop[j,None,:]-ab).clamp_min_(1)
   if j==0:
    total=sim.masked_fill_(sim>=1.,-128.)
   else:total.add_(sim)
   del ab,sim
  total*=.20
  row,n=block(loc)
  total[torch.as_tensor(row,device=dev).long(),torch.as_tensor(n,device=dev).long()]=-2.
  val,ix=total.topk(192)
  pick=ix[:,:128];scores=val[:,:128]
  views=[]
  for j in range(5):
   match=(x[j][q,None]*x[j][pick]).sum(2,dtype=torch.float32)
   views.append(match/(pop[j,q,None]+pop[j][pick]-match).clamp_min_(1))
  view=torch.stack(views,2).half().float()
  focus=.45*view[:,:,0]+.30*view.max(2).values+.25*view.mean(2)
  return pick.int().cpu().numpy(),scores.half().cpu().numpy(),focus.half().cpu().numpy()
 stride=128
 seed,sim,fx=search(idx);verify_part(reg,idx,seed,block)
 a=np.unpackbits(fp[idx[:5]],axis=2)
 b=np.unpackbits(fp[seed[:5]],axis=3)
 exact=(a[:,None]&b).sum(3)/(a[:,None]|b).sum(3).clip(min=1)
 np.testing.assert_allclose(sim[:5],exact.mean(2),atol=.00026)
 assert np.max(exact[:,:,0])<1.
 stamp('probe',torch.cuda.max_memory_allocated()/2**30,round(time.time()-t,1))
 if probe:return
 files=[];ref=root/'reference.npz'
 save(ref,**reg,code=code,history=BASIS23,alias=ASSIGN);files.append(ref)
 for z in range(0,len(origin),4096):
  part=origin[z:z+4096];f=root/f'h{z:06d}.npz'
  if f.is_file():
   j=read(f,'origin','code','index','sim');assert str(j['code'])==code and np.array_equal(j['origin'],part)
   ind=j['index'];sim=j['sim']
  else:
   result=[search(part[j:j+stride])for j in range(0,len(part),stride)]
   ind,sim,focus=map(np.vstack,zip(*result))
   assert np.isfinite(focus).all()and np.isfinite(sim).all() and sim.min()>0 and np.max(np.diff(sim,axis=1))<=0.
   # Verify the full sparse intersection separately. Sort a compact flat key
   # array, avoiding dense document/scaffold masks on the host.
   for j in range(0,len(part),512):verify_part(reg,part[j:j+512],ind[j:j+512],block)
   save(f,origin=part,index=ind,sim=sim,focus=focus,code=code)
  files.append(f)
  if z%20480==0:stamp('history',z+len(part),round(time.time()-t,1),float(sim.mean()))
 done(tag,files,n=len(origin),seed='all eligible',library=len(fp),experiment='historical one-source document and scaffold exclusion',
   seconds=time.time()-t,inputs=[ASSIGN,FPRINT,KEYS23,GUARD,BASIS23],code=code,device=torch.cuda.get_device_name())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true');torch.set_num_threads(TH)
 run(p.parse_args().probe)

