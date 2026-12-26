"""Read only the retained retrospective label spans from an existing development NPZ."""
from pathlib import Path
import zipfile,numpy as np

def _retained(key,keep):
 from panelio import OUT,sha,load
 f=OUT/'publication_guard18.npz'
 if sha(f)!='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9':raise ValueError('unrecognized publication guard')
 veto=~load(f,key)[key]
 keep=np.asarray(keep)
 if keep.shape!=veto.shape or keep.dtype.kind!='b' or np.any(veto&keep):raise ValueError('selection includes date exclusions')
def signed(path,keep):
 from panelio import OUT
 path=Path(path)
 allowed={'offaxis.npz','offaxis_natural.npz','offaxis_bdb.npz','offaxis_c34_clean.npz','prot0_held.npz','family1_held.npz','supported_late.npz'}
 if path.name not in allowed or path.resolve()!=(OUT/path.name).resolve():raise ValueError('not a permitted study panel')
 _retained('conservative_'+path.stem.removesuffix('_held')+'_pair_keep',keep)
 return _spans(path,keep)
def approved_training(path,keep):
 from panelio import O
 if Path(path).resolve()!=(O/'study.npz').resolve():raise ValueError('unrecognized training source')
 _retained('conservative_keep17',keep)
 return _spans(path,keep)

def _spans(path,keep):
 keep=np.asarray(keep)
 if keep.ndim!=1 or keep.dtype.kind!='b':raise ValueError('expected boolean selection aligned to original pair order')
 with zipfile.ZipFile(path,'r') as bag,bag.open('y.npy','r') as stream:
  version=np.lib.format.read_magic(stream)
  parser={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}[version]
  shape,_,dtype=parser(stream)
  assert shape==keep.shape and dtype==np.dtype('i1')
  off=stream.tell()
  edges=np.flatnonzero(np.diff(np.r_[False,keep,False].astype('i1'))!=0)
  y=np.empty(int(keep.sum()),'i1');pos=0
  for lo,hi in edges.reshape(-1,2):
   stream.seek(off+int(lo))
   n=int(hi-lo)
   y[pos:pos+n]=np.frombuffer(stream.read(n),dtype='i1')
   pos+=n
 assert pos==len(y) and np.isin(y,[0,1]).all()
 return y
