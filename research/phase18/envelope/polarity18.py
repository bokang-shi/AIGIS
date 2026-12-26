"""Audit all roles of every selected reference, including outside the shortlist."""
from bank18 import *
def compute():
 if stampfile('polarity').exists():bind('polarity');return
 proof=bind('bank');z=bank()
 p=PHYS/'index.npz';assert sha(p)==proof['historical']['evidence/index.npz']
 wid=read(p,'pointer','early','ids')
 count=len(wid['early']);t=z['native'].ravel().astype('i8')
 idx=wid['ids']
 roles=np.repeat(np.arange(TT*7,dtype='i4'),np.diff(wid['pointer']))
 assert len(roles)==len(idx)
 permitted=wid['early'][idx]
 key=(roles[permitted]//7).astype('i8')*count+idx[permitted]
 mask=(1<<(roles[permitted]%7)).astype('u1')
 unique,i=np.unique(key,return_inverse=True)
 total=np.zeros(len(unique),'u1');np.bitwise_or.at(total,i.ravel(),mask)
 vals=read(ROOT/'neighbours.npz','refs')['refs']
 out=np.zeros_like(vals,'u1')
 for block in range(0,len(t),10000):
  s=slice(block,block+10000);r=vals[s];a,b,c=np.where(r>=0)
  k=t[s][a]*count+r[a,b,c]
  f=np.searchsorted(unique,k);assert np.array_equal(unique[f],k)
  bits=total[f];assert np.all((bits>>b)&1)
  out[s][a,b,c]=bits
 p=ROOT/'roles.npz';compressed(p,role=out)
 collision=((out&(1+4+16+32))!=0)&((out&(2+8+64))!=0)
 archive('polarity',[p],code=sha(Path(__file__)),history=sha(stampfile('bank')),references=int((out>0).sum()),
    ambiguous_entries=int(collision.sum()),distinct_records=len(unique),earlier_mask=int(wid['early'].sum()))
if __name__=='__main__':compute()
