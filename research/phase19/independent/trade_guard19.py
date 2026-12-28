"""Price each displacement separately, without counting any active probability on its replacement."""
import numpy as np
import trade19 as exchange

def guard(packet,orders,offers=None,*,anchor=exchange.DEFAULT):
    exchange.compare(packet,orders)
    if offers is None:offers=exchange.alternatives(packet,orders,anchor=anchor)
    x=packet.native;old=orders[anchor];n=len(old)
    result={}
    for origin in exchange.SUPPLY:
        candidate=offers[origin+'__selective']
        exchange.require(candidate.shape==old.shape and np.array_equal(candidate[:,:5],old[:,:5]),'invalid prefix')
        exchange.require(np.all(candidate[packet.blocked]==old[packet.blocked]),'protected row')
        exchange.require(np.all((candidate!=old).sum(1)<=2),'unexpected displacements')
        exchange.require((np.diff(np.sort(candidate,1),axis=1)>0).all(),'duplicate transfer target')
        row,col=np.nonzero(candidate!=old)
        incoming=candidate[row,col]
        exchange.require(not ((incoming[:,None]==old[row]).any()),'cannot rearrange prior members')
        offer=(incoming[:,None]==x[row]);leave=(old[row,col,None]==x[row])
        exchange.require(np.all(offer.sum(1)==1)and np.all(leave.sum(1)==1),'no aligned native evidence')
        i=leave.argmax(1);j=offer.argmax(1)
        def read(pos):return exchange.measures({k:packet.raw[k][row,pos]for k in exchange.FLAGS})
        before=read(i);after=read(j)
        cost=before[:2].max(0)
        pessimistic=before[2:].min(0)-after[2:].max(0)
        matched=(before[2:]-after[2:]).min(0)
        assert (pessimistic<=matched).all()
        for method,margin in [('matched',matched),('guarded',pessimistic)]:
            keep=(margin>0)&(margin>=3*cost)
            live=old.copy()
            live[row[keep],col[keep]]=incoming[keep]
            exchange.require(np.all(np.diff(np.sort(live,1),axis=1)>0),'guarded duplicate transfer')
            result[origin+'__'+method]=live
    return result
