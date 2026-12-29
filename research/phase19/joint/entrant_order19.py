"""Apply count and order evidence only to new members of the consensus slate."""
import numpy as np
from library_direct19 import take
from signed_service19 import ids
from lead_tail19 import replace_lead
import joint_partitions19 as base

def slate(x,strategy='mean'):
    initial=base.compare(x,'consensus')
    if strategy=='mean':leader=base.compare(x,'mean',group='mixture')[:,0]
    elif strategy=='protected':leader=x['soft'][:,0]
    else:raise ValueError('unknown leader')
    return replace_lead(initial,leader)

def membership(x,start,*,steps=1,rule='votes'):
    if steps not in (1,2):raise ValueError('one or two offers')
    y=start.copy()
    for _ in range(steps):
        proposed=base.replace(x,y,lock=3,required=5)
        if rule!='votes':
            new=proposed!=y
            def present(candidate):
                direct=(candidate[:,:,None]==x['primary'][:,None,:]).any(2)
                return (direct&new).any(1)
            if rule=='require':accept=present(proposed)
            elif rule=='guard':accept=present(proposed)|~present(y)
            else:raise ValueError('unknown nomination rule')
            y[accept]=proposed[accept]
        else:y=proposed
    np.testing.assert_array_equal(y[:,:3],start[:,:3])
    assert np.all((~(y[:,:,None]==start[:,None,:]).any(2)).sum(1)<=steps)
    return y

def movement(x,old,proposed,*,lock=3,rule='observed'):
    if not 0<=lock<=9:raise ValueError('head protection')
    admitted=~(proposed[:,:,None]==old[:,None,:]).any(2)
    rows=np.where(admitted.any(1))[0]
    changed=admitted[rows]
    if not len(rows):return proposed.copy()
    sub=x['split_soft'][:,rows]
    eligible=x['split_support'][:,rows]&x['support'][rows]
    match=sub[:,:,None,:]==proposed[None,rows,:,None]
    active=match.any(3)&eligible[:,:,None]
    rank=1+match.argmax(3)
    a=active[:,:,:,None];b=active[:,:,None,:]
    both=a&b
    before=rank[:,:,None,:]<rank[:,:,:,None]
    agree=(before&both).sum(0)
    seen=both.sum(0)
    def move():
        if rule=='observed':return agree>=4
        if rule=='strict':return agree>=5
        if rule=='majority':return (agree>=3)&(2*agree>seen)
        if rule=='opposing':return (seen-agree)>=4
        if rule=='censored':return agree+(~a&b).sum(0)>=4
        if rule=='magnitude':
            margin=np.log(rank[:,:,:,None]/rank[:,:,None,:])
            return (seen>=3)&(np.sum(margin*both,axis=0)>0.)
        raise ValueError('unsupported order choice')
    passed=move()&changed[:,None,:]&~changed[:,:,None]
    # Entrants can move earlier, leaving all incumbent relative positions
    # intact. Evaluate a second admission in order of its earlier position.
    order=np.broadcast_to(np.arange(10),(len(rows),10)).copy();i=np.arange(len(rows))
    for p in range(lock+1,10):
        for j in range(p,lock,-1):
            prev=order[:,j-1].copy()
            yes=(order[:,j]==p)&passed[i,prev,p]
            order[yes,j-1]=p
            order[yes,j]=prev[yes]
    y=proposed.copy();y[rows]=take(proposed[rows],order)
    np.testing.assert_array_equal(y[:,:lock],proposed[:,:lock])
    np.testing.assert_array_equal(np.sort(y),np.sort(proposed))
    pos=(~changed)
    np.testing.assert_array_equal(y[rows][~take(changed,order)],proposed[rows][pos])
    return y

def predict(x,ok,*,strategy='mean',steps=1,rule='observed',require='votes',lock=3):
    start=slate(x,strategy)
    proposed=membership(x,start,steps=steps,rule=require)
    result=movement(x,start,proposed,lock=lock,rule=rule)
    ids(result,ok)
    np.testing.assert_array_equal(result[~x['support']],x['primary'][~x['support']])
    return result

def from_packet(forest,fp,raw,neutral,primary,native,score,safe,**options):
    x=base.issue(forest,fp,raw,neutral,primary,native,score,safe)
    return predict(x,forest.app.ok,**options)
