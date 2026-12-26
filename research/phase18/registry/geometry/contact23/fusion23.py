"""Query-only experimental combination rules, preserving the original tables."""
from pathlib import Path
import numpy as np
def interleave(a,b,k=10):
 return np.stack([a[:,:k],b[:,:k]],axis=2).reshape(len(a),-1)
def first(a,k=10):
 # Stable de-duplication, ignoring a negative placeholder.
 out=np.empty((len(a),k),'i4')
 for lo in range(0,len(a),1024):
  x=a[lo:lo+1024];mask=(x>=0)&~np.tril(x[:,:,None]==x[:,None,:],k=-1).any(2)
  i,j=np.nonzero(mask&(mask.cumsum(1)<=k));assert len(i)==k*len(x)
  out[lo:lo+len(x)]=x[i,j].reshape(len(x),k)
 return out
def supported_copy(b,unsupported,known):
 move=~known[b];i,j=np.nonzero(move);out=b.copy()
 out[i,j]=unsupported[i,move.cumsum(1)[i,j]-1]
 assert np.array_equal(out[~move],b[~move])and not known[out[move]].any()
 return out
def strategies(b,c,known,d,v=None):
 """No activity labels, panel identity, query IDs or fitted target IDs."""
 assert known[c].all()and b.shape==c.shape and b.shape[1]==10
 old=~known[b];u=np.where(old,b,-1)
 order=np.argsort(~old,axis=1,kind='stable');u=np.take_along_axis(u,order,axis=1)
 S=d['raw'][:,:10];full=d['raw_all'][:,:10];z=d['balanced'][:,:10]
 assert not known[S].any()
 strongest=(full[:,0]==S[:,0]);attested=(z[:,:3]==S[:,:1]).any(1)
 proof=strongest&attested
 # The first two diagnostics only exchange the identities of the current
 # unsupported positions. The onset position and count are fully fixed.
 for key,q in [('native_first',first(interleave(u,S))),('structural_first',first(interleave(S,u)))]:
  yield key,supported_copy(b,q,known)
 mix=first(np.where(proof[:,None],interleave(S,u),interleave(u,S)))
 yield 'priority',supported_copy(b,mix,known)
 # Preserve all supported positions. Fill unused discovery positions with
 # chemically plausible additional supported candidates after two offers.
 old_1=u[:,:1];head=np.where(proof[:,None],S[:,:1],old_1);alt=np.where(proof[:,None],old_1,S[:,:1])
 extra=np.where((c[:,:,None]==b[:,None,:]).any(2),-1,c)
 space=first(np.column_stack((head,alt,extra,u,S)))
 out=b.copy();i,j=np.nonzero(old);out[i,j]=space[i,old.cumsum(1)[i,j]-1]
 assert np.array_equal(b[~old],out[~old])and not (np.diff(np.sort(out,1),axis=1)==0).any()
 yield 'fill',out
 # Same candidate order, reinstate the independent chemistry head for
 # the supported subsequence, with no additional unsupported slots.
 allowed=~known[out];i,j=np.nonzero(~allowed);chem=out.copy();chem[i,j]=c[i,(~allowed).cumsum(1)[i,j]-1]
 yield 'chemical_fill',chem
 yield 'joint_one',first(np.column_stack((b[:,:1],np.where(proof[:,None],S[:,:1],-1),b[:,1:])))
 yield 'joint_two',first(np.column_stack((b[:,:1],S[:,:1],b[:,1:4],S[:,1:2],b[:,4:])))
 yield 'joint_front',first(np.column_stack((np.where(proof[:,None],S[:,:1],-1),b[:,:3],S[:,:2],b[:,3:])))
 yield 'joint_dual',first(np.column_stack((b[:,:1],full[:,:1],b[:,1:4],full[:,1:2],b[:,4:])))
 if v is None:return
 assert np.array_equal(v['frozen'][:,0],S[:,0])
 agree=v['agreement'][:,0]>=2
 adaptive=proof&agree
 measured=adaptive&(v['assay'][:,0]>0)
 contact=v['joint_stable'][:,:10]
 for key,gate in [('majority',adaptive),('assay',measured),('conditional',adaptive&(contact[:,0]==S[:,0]))]:
  proposals=np.where(gate[:,None],S[:,:1],-1)
  yield key,first(np.column_stack((proposals,b)))
  q=first(np.column_stack((proposals,u,S)))
  yield key+'_protected',supported_copy(b,q,known)
 yield 'joint_residual',first(np.column_stack((b[:,:1],contact[:,:1],b[:,1:4],contact[:,1:2],b[:,4:])))
 # Use off-target anchoring only if the validated structural candidate
 # also wins a majority of seeds and the adjusted receptor ranking.
 choose=adaptive&(contact[:,0]==S[:,0]);addition=np.where(choose[:,None],S[:,:1],-1)
 linked=first(np.column_stack((addition,old_1,c)))
 yield 'chemical_plus',linked

