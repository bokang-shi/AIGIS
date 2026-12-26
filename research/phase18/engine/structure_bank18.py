"""Pre-2024 human contact chemistry for a separate resource-augmented run.

Calibration and reference kernels use the structure library only. No patent
evaluation records are opened in this file. Raw protein IDs are not features.
"""
from vintage18 import *
BANK='b4bae69e82d94db11f968f282d588a01a12fe68be3c415edc1ba194fb79f612a'
HEAD=('sequence','participants','semantic','scrambled')
PRIVATE=R if LOCAL else R/'workstation'
CBASE=PRIVATE/'chemistry/contact23'
CHECK='b87c1947bfaa7f25e48778181e42a77891bb0a742358e5859428eeebb0dfbf13'
def library():
 p=CBASE/'templates.npz';doc=CBASE/'bank.json'
 assert sha(doc)==CHECK and sha(p)==load(doc)['files'][p.name]==BANK
 v=read(p);a=axis()
 assert str(v['axis_sha256'])==str(a['axis_sha256'])and np.array_equal(v['acc'],a['acc'])
 assert np.all(np.bincount(v['entity'])==v['frequency'])
 assert len(v['entity'])==12752 and len(v['fp'])==9161
 assert np.all([x[:14]==y[:14]for x,y in zip(v['neutral'],v['original'])])
 assert np.all(v['evidence']>0)
 return v
def similarities(batch,ref,mass):
 a=bits(batch);q=a.sum(2)
 assert a.shape[0]==5 and a.shape[2]==2048 and ref.shape[0]==5
 score=0.
 for k,(x,y)in enumerate(zip(a,ref)):
  match=x@y.T;den=q[k,:,None]+mass[k,None,:]-match
  sim=match/den.clip(1.)
  score=score+(.36 if k==0 else .16)*sim
  if not k:first=sim;alias=(match==q[0,:,None])&(match==mass[0,None,:])
 return first,score,alias
def calibrate(v):
 # Reference neighbourhood normalizers, excluding both direct identifiers
 # and bit-equivalent aliases. Similar queries are never compared to each other.
 ref=bits(v['fp']);mass=ref.sum(2)
 n=len(v['fp']);moments=[];ids=np.unique(v['neutral'].astype('U14'),return_inverse=True)[1].ravel()
 for offset in range(0,n,256):
  part=slice(offset,offset+256)
  first,score,alias=similarities(v['fp'][part],ref,mass)
  assert alias[np.arange(len(first)),np.arange(n)[part]].all()
  omit=alias|(ids[part,None]==ids[None,:]);valid=(~omit).sum(1)
  score[omit]=0.
  mu=score.sum(1)/valid
  sd=np.sqrt(((score**2).sum(1)/valid-mu**2).clip(1.e-8))
  top=np.partition(score,-16,axis=1)[:,-16:].mean(1)
  moments.append(np.stack((mu,sd,top),1))
  if offset%3072==0:stamp('background',offset)
 stats=np.concatenate(moments).astype('f')
 assert stats.shape==(n,3)and np.all(np.isfinite(stats))and stats.min()>0
 # Each permuted compound is matched by fingerprint population and
 # approximate receptor degree. Keep receptor list lengths unchanged.
 groups=np.log2(v['frequency']).astype('i4').clip(max=3)
 rng=np.random.default_rng(803117);index=np.arange(n)
 for group in np.unique(groups):
  sub=np.nonzero(groups==group)[0];order=sub[np.argsort(mass[:,sub].mean(0),kind='stable')]
  for bucket in np.array_split(order,max(1,len(order)//48)):
   if len(bucket)>1:
    cycle=rng.permutation(bucket);index[cycle]=np.roll(cycle,1)
 assert np.array_equal(np.sort(index),np.arange(n)) and (index==np.arange(n)).sum()<4
 return dict(bg=stats,perm=index.astype('i4'),degree=groups,population=mass)
def prepare(v,h,r):
 d=np.unique(v['recipient'])
 assert len(d)==2606 and h['covered'][d].all()
 tag='templates_background'
 target=M/'structure23'
 if (J/(tag+'.json')).is_file():verified(tag)
 else:
  tic=time.time()
  b=calibrate(v)
  f=target/'background.npz'
  save(f,**b,bank=BANK,axis=v['axis_sha256'],donors=d)
  done(tag,[f],basis=BANK,seconds=time.time()-tic,seed=803117,calibration='sixteen nearest non-aliases')
 parts={}
 for arm in HEAD:
  tag='templates_kernel_'+arm
  if (J/(tag+'.json')).is_file():verified(tag);continue
  tic=time.time()
  raw,k=build(d,arm,h,r,parts)
  assert len(raw)==2606 and raw.shape==(2606,len(v['acc']))
  # Direction of each column is stored with a small scale floor, so a
  # nearly unsupported receptor does not earn an unbounded amplification.
  gain=np.linalg.norm(k,axis=0).clip(.055).astype('f')
  f=target/(arm+'.npz')
  save(f,conditional=k.astype('f2'),traditional=raw.astype('f2'),scale=gain,bank=BANK,axis=v['axis_sha256'],donors=d)
  z=read(f)
  for name,matrix in [('conditional',k),('traditional',raw)]:
   assert np.max(np.abs(z[name].astype('f')-matrix))<.001
  done(tag,[f],basis=BANK,biology=TAGS,chemistry=ROLE,seconds=time.time()-tic)
  del k,raw,z,matrix;gc.collect()
if __name__=='__main__':
 assert SCOPE=='publication'
 with threadpool_limits(limits=TH,user_api='blas'):prepare(library(),*material())
