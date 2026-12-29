"""Canonical external k=100 prefix and stable order for exact ties among new recipients."""
from roster18 import RosterControl
from protected18 import ProtectedReceiver
from receiver18 import Receiver
import torch
def prefix(out,k):
 if type(k)!=int or not (1<=k<=100):raise ValueError('External guard uses canonical k=100, requested k must be 1..100')
 top,allocation,slot,inside=out
 pos=slot[:,:k]
 return top[:,:k],allocation[:,:k],(pos//100)*k+(pos%100),inside.reshape(len(top),-1,100)[:,:,:k].reshape(len(top),-1)
def rerank(roster,within,old):
 pos=roster.positions(old)
 k=old.shape[1];blocks=[]
 for g,ids in enumerate(roster.parts[1]):
  # Recipient ties prefer the smaller immutable reviewed row.
  # Keep the k=100 native reference tie convention for supported donors.
  source=within.index_select(1,ids)
  order=source.topk(k,dim=1).indices if g==4 else torch.argsort(source,dim=1,descending=True,stable=True)[:,:k]
  blocks.append(ids[order])
 inside=torch.cat(blocks,1)
 top=inside.gather(1,pos)
 return top,pos,inside
class ExternalRosterControl(RosterControl):
 def ranked(self,evidence,k):
  raw=dict(evidence,within=evidence['original_within'])
  original,allocation,_,_=Receiver.ranked(self,raw,100)
  top,pos,inside=rerank(self.roster,evidence['within'],original)
  return prefix((top,allocation,pos,inside),k)
class ExternalProtectedReceiver(ProtectedReceiver):
 def ranked(self,evidence,k):return prefix(super().ranked(evidence,100),k)
