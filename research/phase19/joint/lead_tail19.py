"""Independent choice of a lead and the remainder of an original Joint list."""
from types import SimpleNamespace as NS
import numpy as np
from scipy.special import expit,logit,log_expit
from library_profile19 import lookup
from library_direct19 import take,slots
from signed_service19 import ids,verify,decide
from library_policies19 import logits
import portable_depth19 as prior
from mode_joint19 import vote

def posterior(field):
    k=field['candidates']
    teacher=field['teacher'];reported=field['detection'];measured=field['measured']
    active=field['outcome']
    status=expit(reported)
    conditional=expit(measured)
    direct=expit(active)
    positive=.5*(direct+status*conditional)
    negative=status*(1.-conditional)
    expected=.5*(positive+expit(teacher))
    comparative=logits(field)
    entry,base=comparative['paired']
    trade=comparative['trade'][0]
    def link(a):return logit(np.clip(a,1.e-6,1.-1.e-6))
    # The deficit model scores reward minus loss directly. Its 4x slope
    # matches the first-order logit expansion at half probability.
    options=dict(current=base,pooled=link(expected),value=4.*(expected-.5*negative),
        teacher=teacher,detected=link(positive),conditional=reported+log_expit(measured),
        retrieval=active,agreement=.5*teacher+.5*measured,trade=trade)
    admission=dict(blend=.5*(entry+trade),trade=trade,positive=link(positive),
           report=reported,penalty=.5*(entry+trade)+log_expit(measured))
    verify(all(x.shape==k.shape and np.isfinite(x[k>=0]).all()for x in
           [*options.values(),*admission.values()]),'invalid calibrated logits')
    return NS(options=options,admission=admission,ids=k,negative=negative,sign=measured)

def head(v,s,ok,method):
    # Admission is always blended, including for single-head ablations.
    score=s.options[method]
    order=decide(s.ids,s.admission['blend'],score,ok)
    order[~v.clear]=v.original[~v.clear]
    np.testing.assert_array_equal(np.sort(order),np.sort(v.original))
    position=lookup(s.ids,order,score,0.)
    sign=lookup(s.ids,order,s.sign,0.)
    heads,_=vote(v.fp,v.alias,order,position[:,0]-position[:,1],sign[:,0]-sign[:,1],v.clear)
    value=NS(fp=v.fp,original=order,use=v.use,clear=v.clear,alias=v.alias,
             strength=position,sign=sign,heads=heads)
    return prior.rank(value,'own','local',True)

def replace_lead(order,leader):
    # Stable raise, retaining the order of every other record.
    mask=order==leader[:,None]
    verify(np.all(mask.sum(1)==1),'unavailable lead')
    return take(order,np.argsort(~mask,axis=1,kind='stable'))
def majority(reference,first,second,third):
    x,y,z=first[:,0],second[:,0],third[:,0]
    leader=np.where((x==y)|(x==z),x,np.where(y==z,y,reference[:,0]))
    return replace_lead(reference,leader)
def tail(v,s,current,method='trade',*,lock=3,risk=False):
    """A challenger replaces a discarded member in place, preserving survivors."""
    if lock not in (1,3,5):raise ValueError('guard length')
    score=s.admission[method]
    positions=slots(current,s.ids)
    allowed=(s.ids>=0)&v.clear[:,None]&(positions>lock)
    inside=allowed&(positions<=10)
    outside=allowed&~inside
    # Discard low utility first. When scores tie a prior member survives.
    left=np.argsort(np.where(inside,score,np.inf),axis=1,kind='stable')[:,:10]
    right=np.argsort(-np.where(outside,score,-np.inf),axis=1,kind='stable')[:,:10]
    good=take(inside,left)&take(outside,right)&(take(score,right)>take(score,left))
    if risk:good&=take(s.negative,right)<take(s.negative,left)
    r,c=np.nonzero(good)
    old=left[r,c];new=right[r,c]
    index=positions[r,old]-1
    result=current.copy()
    result[r,index]=s.ids[r,new]
    np.testing.assert_array_equal(result[:,:lock],current[:,:lock])
    np.testing.assert_array_equal(result[~v.clear],current[~v.clear])
    return result
def make(field,ok,fp,raw,neutral,safe):
    return prior.make(field,ok,fp,raw,neutral,safe,'blend'),posterior(field)
def rank(field,ok,fp,raw,neutral,safe,*,leader='pooled',admit='trade',risk=False):
    v,s=make(field,ok,fp,raw,neutral,safe)
    base=prior.rank(v,'own','local',True)
    if leader in ('majority','teachers'):
        pick=('current','pooled','value')if leader=='majority'else ('teacher','detected','trade')
        candidate=majority(base,*[base if k=='current'else head(v,s,ok,k)for k in pick])
    elif leader in s.options:
        candidate=head(v,s,ok,leader)if leader!='current'else base
    else:raise ValueError('unsupported lead')
    contender=replace_lead(base,candidate[:,0])
    final=tail(v,s,contender,admit,risk=risk)
    ids(final,ok)
    return final
def comparison(field,ok,fp,raw,neutral,safe):
    v,s=make(field,ok,fp,raw,neutral,safe)
    base=prior.rank(v,'own','local',True)
    result={'current':base}
    for name in s.options:
        proposal=head(v,s,ok,name)
        if name=='current':
            np.testing.assert_array_equal(proposal,base)
            continue
        result['whole_'+name]=proposal
        result['head_'+name]=replace_lead(base,proposal[:,0])
    result['head_majority']=majority(base,base,result['whole_pooled'],result['whole_value'])
    result['head_teachers']=majority(base,result['whole_teacher'],result['whole_detected'],result['whole_trade'])
    for name in s.admission:
        x=tail(v,s,base,name)
        if name=='blend':np.testing.assert_array_equal(x,base)
        result['tail_'+name]=x
        result['safer_'+name]=tail(v,s,base,name,risk=True)
    for lock in (1,5):result['protect'+str(lock)]=tail(v,s,base,lock=lock)
    for lead in ('pooled','value','majority','teachers'):
        for method in ('trade','penalty'):
            current=result['head_'+lead]
            result[lead+'_'+method]=tail(v,s,current,method)
    for k,y in result.items():
        ids(y,ok);np.testing.assert_array_equal(y[~v.clear],field['primary'][~v.clear])
        if k.startswith(('head_','whole_')):np.testing.assert_array_equal(np.sort(y),np.sort(base))
        if k.startswith(('tail_','safer_')):np.testing.assert_array_equal(y[:,:3],base[:,:3])
    return result
