"""Training-only pseudo-cold episodes for a full-axis admission model.

Generate a new ligand index *after* each nested exclusion. The episode fit interface
exposes only fitted rows. A separate supervision object contains pseudo-cold probes.
"""
from pathlib import Path
import sys,os,hashlib,json,gc,math,time
import numpy as np
from dataclasses import dataclass
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'engine'))
if 'RUN' not in os.environ:
 libs=Path.home()/'Documents/Ballester-runtime/aigis/phase11/2026-12-12'
 sys.path.extend(str(libs/part)for part in ('lib','nnaux','nnlib'))
from route18 import *
if LOCAL:
 ROOT=R/'fixed/expanded';RESULT=ROOT/'results';WEIGHTS=ROOT/'models';REPORT=HERE/'reports/expanded';CACHE=ROOT/'cache'
else:
 RESULT=O/'fixed/expanded';WEIGHTS=M/'fixed/expanded';REPORT=F/'fixed/expanded';CACHE=SCR/'fixed/expanded'
SOURCE=('x','target','label','px','end','source','trdoc','lig','tr')
GROUPS=5
def hasharrays(*arrays):
 h=hashlib.sha256()
 for a in arrays:
  a=np.ascontiguousarray(a);h.update(a.dtype.str.encode());h.update(repr(a.shape).encode());h.update(a.view(np.uint8))
 return h.hexdigest()
def bank_id(p):return hasharrays(*[p[k]for k in SOURCE])
def training(p):return {k:p[k]for k in (*SOURCE,'n')}
def code_id(files):
 return {Path(f).name:sha(f)for f in files}
def receipt(path,tags,name=None,**more):
 if name is None:name=path.with_suffix('.json')
 write(name,dict(utc=time.strftime('%FT%TZ',time.gmtime()),sha=sha(path),size=path.stat().st_size,filename=path.name,identity=tags,**more))
def check(path,tags,name=None):
 if name is None:name=path.with_suffix('.json')
 if not(name.exists()and path.exists()):return False
 x=load(name)
 return x['identity']==tags and x['filename']==path.name and x['size']==path.stat().st_size and x['sha']==sha(path)
def assignments(p,kind):
 # Inner blocks are built solely from the outer training proteins. Family here denotes
 # a reproducible domain-similarity component, not the pre-existing family1 split.
 d,ix=np.unique(p['target'],return_inverse=True);ix=ix.ravel()
 seq=axis()['seq_group'][d];adj=(seq[:,None]==seq[None,:])
 if kind=='domain':
  sim=0
  for name in ['pfam','interpro']:
   path=A/'full'
   assert np.array_equal(read(path/(name+'_meta.npz'),'acc')['acc'],axis()['acc'])
   z=sparse.load_npz(path/(name+'.npz'))[d].tocsr().astype('f')
   z=z.multiply(np.log1p(len(d)/(1+np.array(z.sum(0)).ravel()))).tocsr()
   z=z.multiply(1/np.sqrt(z.multiply(z).sum(1).A).clip(1e-6)).tocsr()
   sim+=.5*(z@z.T).toarray()
  adj|=sim>=.48
 else:assert kind=='sequence'
 num,g=sparse.csgraph.connected_components(sparse.csr_matrix(adj),directed=False)
 # Balance by number of historical observations, without inspecting activity.
 weight=np.bincount(g[ix],minlength=num);slot=np.zeros(num,'i4');cost=np.zeros(GROUPS)
 for c in np.argsort(-weight,kind='stable'):
  j=np.argmin(cost);slot[c]=j;cost[j]+=weight[c]
 block=slot[g];out=np.full(p['n'],-1,'i4');out[d]=block
 assert np.all((block[:,None]==block[None,:])[adj])and set(np.unique(block))==set(range(GROUPS))
 return out
def select_rows(p,hidden,banned,rng,count):
 x=p['x'];t=p['target'];n=len(p['lig']);cand=hidden[t]
 # Moderate inverse-frequency sampling avoids filling entire episodes with a single document.
 # Sample by studies first, limiting document subtraction from the inner donor set.
 freq=np.bincount(t,minlength=p['n'])
 weight=(freq[t]+8.)**-.43
 weight/=np.bincount(x)[x]**.5
 def draw(permit,num):
  idx=np.flatnonzero(permit);ndoc=p['trdoc'][idx]
  docs,r=np.unique(ndoc,return_inverse=True);r=r.ravel()
  mass=np.bincount(r,weights=weight[idx])**.63
  order=np.argsort(rng.exponential(size=len(mass))/mass)
  take_doc=np.argsort(order)[r]
  # Spread the probes over many studies while keeping entire selected studies out of the bank.
  seq=np.lexsort((rng.uniform(size=len(idx)),r))
  starts=np.cumsum(np.r_[0,np.bincount(r)[:-1]])
  within=np.argsort(seq)-starts[r]
  key=take_doc+(within//14)*len(docs)+rng.uniform(size=len(idx));probe=x[idx[np.argsort(key)]]
  _,u=np.unique(probe,return_index=True)
  return probe[np.sort(u)[:num]]
 latent=np.bincount(x[cand],minlength=n)>0
 permit=~banned[x]
 c=int(.68*count)
 h=draw(permit&cand,c);native=draw(permit&~latent[x],count-c)
 out=np.sort(np.r_[h,native])
 assert len(out)==count and np.unique(out).size==count and not banned[out].any()
 return out
def compact(p,where):
 x=p['x'][where];used,idx=np.unique(x,return_inverse=True)
 f={k:p[k][where]for k in SOURCE if k not in ('x','lig')}
 f.update(lig=p['lig'][used],x=idx.ravel().astype('i4'),n=p['n'])
 return f
def mini(f):
 # A bounded, realistic CPU fixture. Never used in the CUDA campaign.
 d,c=np.unique(f['target'],return_counts=True)
 keep=d[np.argsort(-c)[5:53]]
 ix=np.flatnonzero(np.isin(f['target'],keep))
 pick=np.random.default_rng(663851).choice(ix,min(1600,len(ix)),replace=False)
 return compact(f,np.sort(pick))
def episode(p,fold,banned,index,count,tiny=False):
 assert set(p)==set(SOURCE)|{'n'}
 hidden=fold==(index%GROUPS)
 rng=np.random.default_rng(398117+index)
 probes=select_rows(p,hidden,banned,rng,count)
 lookup=np.full(len(p['lig']),-1,'i4');lookup[probes]=np.arange(len(probes));banned[probes]=True
 probe=lookup[p['x']]>=0
 remove_docs=np.unique(p['trdoc'][probe])
 kept=(~hidden[p['target']])&~probe&~np.isin(p['trdoc'],remove_docs)
 f=compact(p,kept)
 if tiny:f=mini(f)
 assert not np.intersect1d(f['lig'],p['lig'][probes]).size
 assert not np.intersect1d(f['trdoc'],remove_docs).size
 assert not np.intersect1d(f['tr'],p['tr'][probe]).size
 assert not np.isin(f['target'],np.flatnonzero(hidden)).any()
 assert not np.intersect1d(axis()['seq_group'][f['target']],axis()['seq_group'][hidden]).size
 q,t,y,c=unique_pairs(lookup[p['x'][probe]],p['target'][probe],p['label'][probe],p['n'])
 sup=dict(ix=p['lig'][probes],q=q,t=t,y=y,hidden=hidden[t])
 assert len(sup['ix'])==count and np.all(q>=0)
 audit=dict(rows=int(len(f['tr'])),ligands=int(len(f['lig'])),proteins=int(len(np.unique(f['target']))),
  queries=count,targets_hidden=int(hidden.sum()),measured=len(y),active=int(y.sum()),active_hidden=int(y[hidden[t]].sum()),measured_hidden=int(hidden[t].sum()),
  omitted_docs=len(remove_docs),documents=len(np.unique(f['trdoc'])),conflicts=c,hash_train=bank_id(f),
  hash_hidden=hasharrays(np.flatnonzero(hidden)),hash_probe=hasharrays(sup['ix']),hash_docs=hasharrays(remove_docs))
 return f,sup,audit
def fingerprints(f,ix):
 file=D/'prints.npy'
 assert sha(file)=='0fdb28888a1c0287a736f178d7fed647da24cb4f6f6d49fdbee0994325aed334'
 raw=np.load(file,mmap_mode='r')
 return raw[f['lig']],raw[ix]
@torch.no_grad()
def inner_nn(a,b,device,k=128):
 """Separate exhaustive search after group, ligand and document subtraction."""
 dtype=torch.float32 if device=='cpu'else torch.float16
 def unpack(x):
  bits=torch.arange(8,device=device,dtype=torch.uint8)
  t=torch.as_tensor(x,device=device);u=(((t[...,None]>>bits)&1).view(len(t),5,2048)).transpose(0,1).contiguous().to(dtype)
  return u,u.sum(-1,dtype=torch.float32)
 na=len(a);assert na>=k
 x=torch.empty((5,na,2048),dtype=dtype,device=device);z=torch.empty((5,na),dtype=torch.float32,device=device)
 for s in range(0,na,3072):x[:,s:s+3072],z[:,s:s+3072]=unpack(a[s:s+3072])
 scores=[];idx=[]
 block=128 if device=='cpu'else 256
 for s in range(0,len(b),block):
  y,c=unpack(b[s:s+block])
  for j in range(5):
   inter=(y[j]@x[j].T).float()
   sim=inter/(z[j][None]+c[j][:,None]-inter).clamp_min_(1.)
   if j==0:mean=sim.clone();mx=sim;first=sim
   else:mean+=sim;mx=torch.maximum(mx,sim)
  mean*=.2
  v,r=torch.stack([mean,.45*first+.30*mx+.25*mean],dim=1).topk(k,dim=-1)
  scores.append(v.cpu().numpy());idx.append(r.int().cpu().numpy())
  del inter,sim,mx,first,mean
 s=np.concatenate(scores);j=np.concatenate(idx)
 assert np.isfinite(s).all()and np.all((s>=0)&(s<=1.00001))and np.all(np.diff(s,axis=-1)<=0)
 assert np.all(np.diff(np.sort(j,-1),axis=-1)>0)
 for i in [0,len(b)-1]:
  u=np.unpackbits(b[i],axis=1)
  for h in range(2):
   v=np.unpackbits(a[j[i,h]],axis=2)
   r=(v&u).sum(-1)/(v|u).sum(-1).clip(1)
   w=r.mean(-1)if h==0 else .45*r[:,0]+.30*r.max(-1)+.25*r.mean(-1)
   np.testing.assert_allclose(w,s[i,h],atol=2.e-6)
 return j,s
def final_nn(p,device):
 # A verified outer bank cannot be used by the inner fitting routine.
 if not LOCAL and (O/'ligands'/p['name']/'b000000.npz').is_file():
  choices=[load_nn(p,i,128)for i in range(2)]
  j=np.stack([b[0]for b in choices],axis=1);s=np.stack([b[1]for b in choices],axis=1)
  assert j.shape==s.shape==(len(p['ix']),2,128)and j.min()>=0 and j.max()<len(p['lig'])
  assert np.isfinite(s).all()and np.all(np.diff(s,axis=-1)<=0)
  return j,s
 return inner_nn(*five(p),device)
def responses(f,j,s):
 """Information from filtered training rows only. Donor order is sorted global row."""
 assert set(f)==set(SOURCE)|{'n'}
 nt=len(f['lig']);n=len(j)
 d,v=np.unique(f['target'],return_inverse=True);v=v.ravel();nprot=len(d)
 assert np.array_equal(np.unique(f['x']),np.arange(nt))and len(j)==len(s)
 body=f['x'];u,inv,c=np.unique(body.astype('i8')*nprot+v,return_inverse=True,return_counts=True)
 inv=inv.ravel();rid=u//nprot;col=u%nprot
 cnt=np.bincount(col,minlength=nprot)
 scale=(1./c[inv]).astype('f');density=np.bincount(rid,minlength=nt)
 scale/=density[body]**.5
 case0=f['label'].astype('f');check=np.isfinite(f['px'])
 dose=np.where(check,np.tanh(.8*(f['px']-6.)),0.).astype('f')
 def matrix(outcome):
  return sparse.csr_matrix((scale*outcome,(body,v)),shape=(nt,nprot))
 adj={}
 for key,val in [('pos',case0),('neg',1-case0),('dose',dose),('coverage',check.astype('f')),('ec',f['end'].astype('f')),('original',f['source'].astype('f'))]:adj[key]=matrix(val)
 known=np.bincount(inv,weights=case0)
 counts={'support':cnt,'active_ligands':np.bincount(col[known>0],minlength=nprot),'weak_ligands':np.bincount(col[known==0],minlength=nprot),
  'quantitative':np.bincount(v,weights=check.astype('f'),minlength=nprot)/np.bincount(v,minlength=nprot)}
 rows={};aux={}
 balances=np.power((cnt+5)/25,-.16).astype('f')
 for h,k,temp,beta in [(0,128,14.,.28),(1,48,32.,.16)]:
  nbr=j[:,h,:k];sim=s[:,h,:k].astype('f')
  weight=np.exp((sim-sim[:,:1])*temp)/np.power(1+np.arange(k,dtype='f'),beta)
  weight/=weight.sum(1,keepdims=True)
  mat=sparse.csr_matrix((weight.ravel(),nbr.ravel(),np.arange(0,(n+1)*k,k)),shape=(n,nt))
  aux['sim'+str(h)]=sim[:,0];aux['simtail'+str(h)]=sim[:,-1]
  aux['density'+str(h)]=(weight*weight).sum(1)
  for name,support in adj.items():
   if h==1 and name not in ('pos','neg','dose'):continue
   v1=(mat@support).toarray().astype('f')*balances
   rows[name+str(h)]=v1
 aux['assayed_donors']=(rows['pos0']+rows['neg0']>0).sum(1).astype('f')
 aux['positive_donors']=(rows['pos0']>0).sum(1).astype('f')
 aux['positive_burden']=rows['pos0'].sum(1);aux['negative_burden']=rows['neg0'].sum(1)
 return d,rows,counts,aux

