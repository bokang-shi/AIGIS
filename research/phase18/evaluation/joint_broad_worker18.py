"""Exact, chemistry-only library neighbours for masked development stress tests."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,tempfile,time
import numpy as np
MODES=('mixed','source','disjoint','random_8','random_96','random_960','scaffold_96','forward','opposite')
HERE=Path(__file__).resolve().parent
INPUT='broad_joint/chemistry.npz'
SRC=HERE/'joint_broad_peers.cpp'
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def validate(d):
 v,w,index,eligible=[np.ascontiguousarray(d[k])for k in ('bits','info','index','eligible')]
 n=len(v);m=len(index)
 assert v.shape==(n,256)and v.dtype==np.uint8 and w.shape==(n,8)
 assert index.dtype==w.dtype==eligible.dtype==np.int32
 assert index.shape==eligible.shape==(m,)and 0<m<=n and index.min()>=0 and index.max()<n
 assert len(np.unique(index))==m and eligible.min()>=1 and eligible.max()<=3
 assert not w[index[(eligible&2)>0],7].any()
 return v,w,index,eligible
def search(d,threads):
 bits,info,idx,eligible=validate(d);n=len(bits)
 with tempfile.TemporaryDirectory()as temp:
  target=Path(temp)/'local.so'
  subprocess.run(['g++','-std=c++17','-march=native','-O3','-fopenmp','-fPIC','-shared',str(SRC),'-o',str(target)],check=True)
  binary=ctypes.CDLL(str(target))
  f=binary.harvest
  u=ctypes.c_void_p;i=ctypes.c_int32
  f.argtypes=[u,i,u,u,i,u,u,u,i];f.restype=i
  dest=np.empty((n,len(MODES),12),'i4');scores=np.empty(dest.shape,'f')
  rc=f(bits.ctypes.data,n,info.ctypes.data,idx.ctypes.data,len(idx),eligible.ctypes.data,
      dest.ctypes.data,scores.ctypes.data,threads)
  assert rc==0
 return dest,scores
def eligible_mask(w,idx,eligible,row,mode):
 selected=w[idx];base=((eligible&1)>0)&(selected[:,0]!=w[row,0])
 if mode=='mixed':return base
 if mode=='source':return base&(selected[:,1]==w[row,1])
 if mode=='opposite':return base&(selected[:,1]!=w[row,1])
 if mode=='disjoint':return base&(selected[:,2]!=w[row,2])
 if mode=='forward':return ((eligible&2)>0)&bool(w[row,7])
 col=MODES.index(mode)
 return base&(selected[:,col]==w[row,col])
def verify(d,dest,scores,count=21):
 bits,info,index,eligible=validate(d)
 assert dest.shape==scores.shape==(len(bits),len(MODES),12)and (np.diff(scores,axis=-1)<=0).all()
 assert (dest>=-1).all()and (dest<len(bits)).all()and (scores>=0).all()and (scores<1).all()
 assert (scores[dest<0]==0).all()and not ((dest==np.arange(len(bits))[:,None,None])).any()
 rnd=np.random.default_rng(187708)
 sample=np.r_[0,1,len(bits)-1,rnd.choice(len(bits),count,replace=False),
   np.flatnonzero(info[:,7])[:3],np.flatnonzero(info[:,1]==0)[:2]]
 pop=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype='i4')
 ref=bits[index]
 for i in sample:
  num=pop[bits[i]&ref].sum(1,dtype='i4');denom=pop[bits[i]|ref].sum(1,dtype='i4')
  sims=num.astype('f')/denom.clip(1).astype('f')
  for j,k in enumerate(MODES):
   keep=eligible_mask(info,index,eligible,i,k)
   ranked=np.argsort(-np.where(keep,sims,-1.),kind='stable')[:min(12,int(keep.sum()))]
   np.testing.assert_array_equal(dest[i,j,:len(ranked)],index[ranked])
   np.testing.assert_array_equal(scores[i,j,:len(ranked)],sims[ranked])
   assert (dest[i,j,len(ranked):]==-1).all()
 return len(sample)
def main():
 p=argparse.ArgumentParser();r=Path(os.environ['RUN'])
 p.add_argument('--threads',type=int,default=4)
 p.add_argument('--cert',required=True)
 p.add_argument('--source',type=Path,default=r/'inputs/evaluation'/INPUT)
 p.add_argument('--out',type=Path,default=r/'publication/results/broad_joint')
 opt=p.parse_args()
 assert os.environ.get('PBS_JOBID')and os.environ.get('AIGIS_X18_SCOPE')=='publication'
 assert sha(opt.source)==opt.cert and 1<=opt.threads<=4
 first=time.monotonic()
 with np.load(opt.source,allow_pickle=False)as src:d={k:src[k]for k in src.files}
 assert set(d)=={'bits','info','index','eligible'}
 print('start',len(d['bits']),len(d['index']),flush=True)
 dest,scores=search(d,opt.threads)
 checks=verify(d,dest,scores)
 out=opt.out;out.mkdir(exist_ok=True,parents=True)
 target=out/'peers.npz';temp=target.with_name('peers.tmp.'+str(os.getpid()))
 with temp.open('wb')as f:np.savez_compressed(f,ids=dest,scores=scores,methods=np.asarray(MODES))
 os.replace(temp,target)
 info=dict(source=opt.cert,job=os.environ['PBS_JOBID'],files={k.name:sha(k)for k in (Path(__file__),SRC)},
    expected=sha(target),size=target.stat().st_size,threads=opt.threads,verified=checks,seconds=round(time.monotonic()-first,2))
 receipt=out/'peers.json';receipt.write_text(json.dumps(info,indent=1,sort_keys=True)+'\n')
 print('verified',info,flush=True)
if __name__=='__main__':main()
