"""Only changes with two observed places in both ballots can contest incumbency."""
import numpy as np
from library_direct19 import slots
import molecular_depth19 as peer

def lead(order,permission):
    # The challenger can jump intervening nominations without altering their
    # relative order. At most one challenger is admissible in a row.
    if np.any(permission.sum(1)>1):raise ValueError('several new winners')
    return np.take_along_axis(order,np.argsort(~permission,axis=1,kind='stable'),axis=1)

def decisions(before,after,base,field,key,clear):
    x=slots(before,base);y=slots(after,base)
    i,j=field.a,field.b
    seen=(x<=10)&(y<=10)
    both=seen[:,i]&seen[:,j]
    cross=both&(x[:,i]<x[:,j])&(y[:,i]>y[:,j])
    winner=((x[:,i]==1)&(y[:,j]==1)&(i==0))
    n,s=field.votes[key].transpose(2,0,1)
    strong=(n>=3)&(-s>1.645*np.sqrt(n))
    support=(n>=3)&(s>0)
    legal=clear[:,None]&cross
    frequent=peer.permit(field,key)[:,i,j]
    previous=peer.permit(field)[:,i,j]
    latest=frequent&~previous&clear[:,None]
    signed=field.valid&(field.margin<=0)
    result={}
    for label,permit in dict(primary=~strong,local=np.ones_like(winner),positive=support,
                        measured=signed,cautious=support&signed).items():
        m=np.zeros_like(before,dtype=bool)
        m[:,j[i==0]]=(winner&legal&permit)[:,i==0]
        result[label]=lead(base,m)
    for label,permit in dict(corroborated=latest&both,body=latest&both&(i>0),
                        rotate=legal&support,flipped=legal&signed&~strong,
                        grounded=legal&((i>0)|winner)&~strong).items():
        p=np.zeros((*base.shape,base.shape[1]),bool)
        p[:,i,j]=permit
        result[label]=peer.advance(base,p)
    for name,value in result.items():
        np.testing.assert_array_equal(value[~clear],base[~clear])
        np.testing.assert_array_equal(np.sort(value),np.sort(base))
        if name in ('primary','local','positive','measured','cautious'):
            changed=np.flatnonzero((value!=base).any(1))
            np.testing.assert_array_equal(value[changed,0],after[changed,0])
            np.testing.assert_array_equal(base[changed,0],before[changed,0])
    return result
