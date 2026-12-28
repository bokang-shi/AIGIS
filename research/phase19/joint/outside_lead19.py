"""Test whether independent leaders from separate chemistry transfer to a new list.

Use one supplied library per call. No model fitting or external reference set.
"""
from types import SimpleNamespace as Box
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from library_graph19 import canonical

WIDTH=2637
def assert_order(ids,n):
    if ids.shape!=(n,10)or ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=WIDTH:
        raise ValueError('Ten eligible integer targets required')
    if np.any(np.diff(np.sort(ids,axis=1),axis=1)<=0):raise ValueError('Duplicate nominations')
def check_rows(now,previous):
    np.testing.assert_array_equal(np.sort(now,axis=1),np.sort(previous,axis=1))
def edges(x,bound=.30):
    from rdkit.DataStructs import CreateFromBinaryText,BulkTanimotoSimilarity
    v=[CreateFromBinaryText(row.tobytes())for row in x]
    ii=[];jj=[];ww=[]
    for i in range(1,len(x)):
        s=np.asarray(BulkTanimotoSimilarity(v[i],v[:i]),'f8')
        j=np.flatnonzero(s>=bound)
        if len(j):
            ii.append(np.full(len(j),i,'i4'));jj.append(j.astype('i4'));ww.append(s[j])
    if not ii:return np.empty(0,'i4'),np.empty(0,'i4'),np.empty(0,'f8')
    return np.concatenate(ii),np.concatenate(jj),np.concatenate(ww)
def neighbours(fp,raw,neutral,valid,*,minimum=.30):
    alias,allow,rep=canonical(raw,neutral,fp,valid)
    i,j,w=edges(fp[rep,0],minimum)
    # Deterministic tie order is the same on a reordered or duplicated submission.
    draw=np.array([int.from_bytes(hashlib.sha256(b'speaker'+fp[r].tobytes()).digest()[:4],'little')%10 for r in rep])
    return Box(rep=rep,alias=alias,valid=allow,i=i,j=j,w=w,minimum=minimum,draw=draw)
def regions(space,radius=.40):
    if radius<space.minimum:raise ValueError('Chemical graph too shallow')
    i=space.w>=radius;size=len(space.rep)
    labels=np.full(len(space.valid),-1,'i4')
    if size:
        y=csr_matrix((np.ones(i.sum(),'i1'),(space.i[i],space.j[i])),shape=(size,size),copy=True)
        _,group=connected_components(y,directed=False)
        m=np.full(len(labels),-1,'i4');m[space.alias[space.rep]]=group
        labels=m[space.alias]
        if not np.array_equal(labels>=0,space.valid):raise ValueError('Inactive aliases')
    return labels
def campaign(space,role,group):
    n=len(group);assert_order(role,n)
    r=space.rep
    if not len(r):return None
    members=group[r];mass=np.bincount(members)
    owner=np.zeros(n,'i4');owner[space.alias[r]]=r
    value=role[r].astype('i4')
    # A (component, receptor) count is a summand to subtract. Only the
    # nomination positions actually observed in the independent ten matter.
    tagged=value+members[:,None].astype('i8')*WIDTH
    keys,inverse,count=np.unique(tagged,return_inverse=True,return_counts=True)
    ix=inverse.reshape(value.shape)
    head=np.bincount(ix[:,0],minlength=len(keys))
    two=np.bincount(ix[:,1],minlength=len(keys))
    random=np.bincount(ix[np.arange(len(r)),space.draw],minlength=len(keys))
    def total(b):return np.bincount(keys%WIDTH,weights=b,minlength=WIDTH).astype('i8')
    return Box(keys=keys,group=group,local=mass[group.clip(min=0),None],
        counts=np.stack((count,head,two,random)).astype('i4'),
        global_counts=np.stack([total(b)for b in (count,head,two,random)]).astype('i4'),
        support=space.valid,rep=r,owner=owner[space.alias])
def lookup(c,order):
    query=c.group[:,None].astype('i8')*WIDTH+order
    slot=np.searchsorted(c.keys,query).clip(max=len(c.keys)-1)
    local=np.where(c.keys[slot][None]==query,c.counts[:,slot],0)
    outside=c.global_counts[:,order]-local
    return local,outside
def matched(c,order,n):
    # External nomination counts only. Ignore a recipient component completely.
    # Adjacent exposure ranks are a deterministic propensity exchange control.
    s=np.zeros(n.shape,'f8')
    for k in np.unique(c.group[c.support&(c.local[:,0]>3)]):
        j=np.flatnonzero(c.group==k)
        lo,hi=np.searchsorted(c.keys,[int(k)*WIDTH,(int(k)+1)*WIDTH])
        count=c.global_counts[:2].copy();count[:,c.keys[lo:hi]%WIDTH]-=c.counts[:2,lo:hi]
        pos=np.flatnonzero(count[0]>0)
        if len(pos)<2:continue
        ids=pos[np.argsort(count[0,pos],kind='stable')]
        index=np.arange(len(ids))^1
        if index[-1]==len(ids):index[-1]=len(ids)-2
        donor=ids[index]
        prob=np.zeros(WIDTH,'f8')
        prob[ids]=count[1,donor]/count[0,donor]
        s[j]=n[j]*prob[order[j]]
    return s
def value(count,n,mode='strict'):
    p=(count+1.)/(n+10.)
    lo=p-1.645*np.sqrt(p*(1.-p)/(n+11.))
    trust=(count>=8)&(n>=16)&(lo>1./3)
    raw=.5*np.maximum(0.,np.log(9.*p/(1.-p)))
    if mode=='soft':
        weight=np.minimum(1.,count/8.)*np.minimum(1.,n/16.)*np.clip((lo-.1)/(.4-.1),0.,1.)
        return raw*weight
    return np.where(trust,raw,0.)
def fields(c,order,role,*,diagnostics=False):
    if c is None:return {'main':np.zeros(order.shape,'f8')}
    local,outer=lookup(c,order)
    role=role[c.owner]
    self_nomination=(order[:,:,None]==role[:,None,:]).any(2)
    l=(local[0]-self_nomination).clip(min=0)
    size=c.local-1
    legal=c.support[:,None]&(l>=3)&(l>=.10*size)
    n,h,second,random=outer
    bonus=value(h,n)
    y={'main':np.where(legal,bonus,0.)}
    if not diagnostics:return y
    more=c.support[:,None]&(l>=8)&(l>=.25*size)
    inside=(local[1]-(order==role[:,:1])).clip(min=0)
    y.update(second=legal*value(second,n),random=legal*value(random,n),exchange=legal*value(matched(c,order,n),n),
         inside=legal*value(inside,l),soft=legal*value(h,n,'soft'),corroborated=more*bonus,
         occurrence=legal*value(n,np.maximum(n,len(c.rep)-c.local)),
         saturated=legal*np.minimum(np.log(2.5),bonus),credible=legal*value(h,n)*np.minimum(1.,l/12.))
    return y
def decide(old,u,rule='first'):
    ix=np.argsort(np.log(np.arange(1.,11.))-u,axis=1,kind='stable')
    if rule=='all':
        val=np.take_along_axis(old,ix,1)
    else:
        top=ix[:,0];rows=np.arange(len(old))
        if rule=='swap':
            val=old.copy();val[rows,top]=old[:,0];val[:,0]=old[rows,top]
        elif rule=='first':
            pos=np.arange(10)[None,:]
            loc=np.where(pos==0,top[:,None],np.where(pos<=top[:,None],pos-1,pos))
            val=np.take_along_axis(old,loc,1)
        else:raise ValueError('Unknown ordering rule')
    check_rows(val,old)
    return val
def apply(order,independent,fp,raw,neutral,valid,*,rating=None):
    """Move at most one new leader. Requires ten original-axis independent forecasts."""
    assert_order(order,len(fp));assert_order(independent,len(fp))
    if rating is not None:assert_order(rating,len(fp))
    g=neighbours(fp,raw,neutral,valid,minimum=.40)
    z=regions(g,.40)
    current=fields(campaign(g,independent,z),order,independent)['main']
    if rating is not None:
        more=fields(campaign(g,rating,z),order,rating)['main']
        current=np.minimum(current,more)
    return decide(order,current)
def study(g,stage,role,*,other):
    n=len(g.valid);labels=regions(g)
    data=campaign(g,role,labels)
    aux={key:campaign(g,y,labels)for key,y in other.items()}
    alternative={key:campaign(g,role,regions(g,r))for key,r in [('closer',.50),('broader',.30)]}
    output={}
    for key,v in stage.items():
        assert_order(v,n)
        a=fields(data,v,role,diagnostics=True)
        if data is None:
            for k in ('second','random','exchange','inside','soft','corroborated','occurrence','saturated','credible'):
                a[k]=a['main']
        for h,c in alternative.items():a[h]=fields(c,v,role)['main']
        agree=a['main']
        for h,c in aux.items():
            a[h]=fields(c,v,other[h])['main']
            agree=np.minimum(a[h],agree)
        a['agree']=agree
        orders={'anchor':v,**{k:decide(v,p)for k,p in a.items()}}
        orders.update(swap=decide(v,a['main'],'swap'),all=decide(v,a['main'],'all'))
        for p in orders.values():
            np.testing.assert_array_equal(p[~g.valid],v[~g.valid])
        output[key]=orders
    return output
