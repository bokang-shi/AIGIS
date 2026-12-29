"""Original-axis decisions on one supplied library. No training or scored outcomes."""
from types import SimpleNamespace as NS
import hashlib
import numpy as np
from scipy.special import log_expit
from signed_service19 import ids,decide,verify
from library_direct19 import slots,take
from library_graph19 import canonical,search
from library_profile19 import build,lookup,KEYS
from library_policies19 import logits
from context_ballot19 import split
from pair_credible19 import guard

TASKS=('active','reported','measured','list')
def portable(forest,fp,raw,neutral,primary,native,score,safe):
    """Reproduce the previously sealed, calibration-only portable forecast."""
    hashes=np.array([hashlib.sha256(row).hexdigest().encode()for row in fp],'S64')
    j=np.lexsort((neutral,raw,hashes))
    reverse=np.argsort(j)
    graph=search(fp[j],raw[j],neutral[j],safe[j])
    data=build(forest.app,graph,primary[j],native[j],{k:score[k][j]for k in KEYS})
    fields=forest.forecast(data)
    return {k:v[reverse]for k,v in fields.items()}

def model(heads):
    # Estimate active reports. The measured sign model only saw labelled
    # observations and receives no artificial negatives from unobserved pairs.
    active=heads['active']
    sign=heads['measured']
    joint=heads['reported']+log_expit(sign)
    value=.64*active+.36*joint
    return NS(enter=value,place=.67*value+.33*heads['list'],sign=sign,reported=joint,
              response=active,list=heads['list'])

def layer(candidates,index,opportunity,placement,sign):
    match=slots(candidates,index)<=candidates.shape[1]
    def get(v):return lookup(candidates,index,v,0.)
    return NS(enter=get(opportunity),place=get(placement),sign=get(sign),found=match)
def mix(y,z,w,first=None):
    t=w if first is None else first
    def average(a,b,scale):
        return np.where(z.found,(1.-scale)*a+scale*b,a)
    return NS(enter=average(y.enter,z.enter,w),place=average(y.place,z.place,t),sign=average(y.sign,z.sign,t))
def ballot(alias,fp,allow,order,place,sign,options):
    v=place[:,:2];s=sign[:,:2]
    gap=.5*((v[:,0]-v[:,1])+(s[:,0]-s[:,1]))
    total,near,far=split(order,alias,allow,None,fp)
    result={'own':guard(total,order,gap)}
    if options:
        both=(near.voters>=3)&(far.voters>=3)&(2*near.other>near.voters)&(2*far.other>far.voters)
        result.update(near=guard(near,order,gap),confirm=guard(total,order,gap,replicated=both),
                      signed=guard(total,order,s[:,0]-s[:,1],'veto'))
    return result
def rank(known,fp,raw,neutral,safe,trust,y,primary,historical,estimates,*,trace=False):
    """Return opt-in alternatives on one library. Historical here means
    raw-computable 36-candidate output from portable(), not archived orders.
    A candidate can enter only when on the current proposal slate.
    """
    n=len(y)
    ids(y,known);ids(primary,known)
    if y.shape!=(n,152) or primary.shape!=(n,10) or primary.min()<0:raise ValueError('required widths')
    alias,approved,_=canonical(raw,neutral,fp,safe)
    if trust.shape!=(n,) or not np.isfinite(trust).all():raise ValueError('graph confidence')
    live=approved&(trust>0)
    result={};details={}
    def store(name,index,p,mode=0,*,hold=None):
        if hold is None:
            order=decide(index,p.enter,p.place,known)
        else:
            missing=(slots(index,hold)>index.shape[1]).any(1)
            z=lookup(index,hold,p.place)
            order=take(hold,np.argsort(-z,kind='stable',axis=1))
            order[missing]=hold[missing]
        order[~live]=primary[~live]
        result[name]=order
        if mode:
            a=lookup(index,order,p.place,0.);s=lookup(index,order,p.sign,0.)
            ok=live&(slots(index,order[:,:2])<=index.shape[1]).all(1)
            variants=ballot(alias,fp,ok,order,a,s,mode>1)
            result.update({name+'__'+k:v for k,v in variants.items()})
            if trace:details[name]=NS(active=a,measured=s,usable=ok)
        return order
    w=historical['candidates']
    ids(w,known)
    np.testing.assert_array_equal(primary,historical['primary'])
    np.testing.assert_array_equal(live,historical['eligible']&approved)
    joint=logits(historical);classic={}
    for name in ('trade','paired'):
        a,b=joint[name]
        loc=NS(enter=a,place=b,sign=historical['measured'])
        current=store('prior_'+name,w,loc,1)
        classic[name]=layer(w,y,a,b,loc.sign)
    for family,heads in estimates.items():
        for k in TASKS:verify(heads[k].shape==y.shape and np.isfinite(heads[k]).all(),k)
        h=model(heads)
        # For the Independent correction, each nominee's rank is an ordinal
        # feature. Missing members share the same modest default.
        position=slots(primary,y).astype('f')
        rank0=-np.log(position)
        linked=NS(enter=h.enter+.40*rank0,place=h.place+.93*rank0,sign=h.sign)
        store(family,y,h,2 if family=='panel'else 1)
        store(family+'_anchored',y,linked,1)
        store(family+'_trade',y,mix(h,classic['trade'],.43,.60),2 if family=='panel'else 1)
        if family!='panel':continue
        store('panel_pair',y,mix(h,classic['paired'],.43,.60),2)
        store('panel_order',y,h,1,hold=primary)
        store('panel_native',y[:,:72],NS(**{k:v[:,:72]for k,v in vars(h).items()}),1)
        store('panel_positive',y,NS(enter=h.response,place=h.response,sign=h.sign),1)
        store('panel_report',y,NS(enter=h.reported,place=h.reported,sign=h.sign),1)
        store('panel_list',y,NS(enter=h.enter,place=h.list,sign=h.sign),1)
        store('panel_molecular',y,mix(linked,classic['paired'],.25,.35),1)
        if 'local'in estimates:
            u=model(estimates['local'])
            base=NS(enter=h.enter+.40*(h.enter-u.enter),place=h.place+.40*(h.place-u.place),sign=h.sign)
            store('panel_relative',y,base,1)
    for k,v in result.items():
        ids(v,known)
        verify(v.shape==(n,10) and v.min()>=0,'incomplete order')
        np.testing.assert_array_equal(v[~live],primary[~live])
        if '__'in k:
            initial=result[k.split('__')[0]]
            np.testing.assert_array_equal(initial[:,2:],v[:,2:])
            np.testing.assert_array_equal(np.sort(initial[:,:2]),np.sort(v[:,:2]))
    return (result,details)if trace else result
