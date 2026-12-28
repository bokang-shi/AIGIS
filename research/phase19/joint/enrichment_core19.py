"""Independent listing-rate contrast and one-move decisions on complete or sparse slates."""
import numpy as np

def rate(local,near,background,away,allow,threshold=16):
    n=np.asarray(near,'f8');m=np.asarray(away,'f8')
    if np.any((local<0)|(background<0)|(local>n)|(background>m)):raise ValueError('Invalid speaker counts')
    a=local+1.;b=n-local+9.;c=background+1.;d=m-background+9.
    odds=np.log((a*d)/(b*c))
    excess=np.maximum(0.,np.abs(odds)-1.645*np.sqrt(1./a+1./b+1./c+1./d))
    return np.where(allow&(n>=threshold)&(m>=threshold),np.clip(.5*np.sign(odds)*excess,-np.log(4.),np.log(4.)),0.)

def displace(current,head):
    if not np.all((head>=0)&((current==head[:,None]).sum(1)==1)):
        raise ValueError('Missing or repeated leader')
    body=current[current!=head[:,None]].reshape(len(current),9)
    return np.column_stack([head,body])
def qualified(base,prior,bonus,change,*,protect=False):
    if not base.shape==prior.shape==bonus.shape==change.shape or base.ndim!=2 or base.shape[1]!=10:
        raise ValueError('Ten proposals per molecule')
    if not np.isfinite(bonus).all() or not np.isfinite(change).all():raise ValueError('Nonfinite evidence')
    if not np.array_equal(np.sort(base),np.sort(prior)):raise ValueError('Inconsistent assignment')
    cost=np.where(base>=0,np.log(np.arange(1.,11.))-(bonus+change),np.inf)
    rank=np.take_along_axis(base,np.argsort(cost,axis=1,kind='stable'),1)
    if protect:
        result=displace(rank,prior[:,0])
    else:result=displace(prior,rank[:,0])
    result=np.where((change!=0).any(axis=1,keepdims=True),result,prior)
    if not np.array_equal(result<0,base<0):raise ValueError('Padding changed')
    return result
def exchange(local,other):
    ix=np.argsort(local,axis=1,kind='stable')
    rev=np.argsort(ix,axis=1)
    v=np.take_along_axis(local,ix,1)
    o=np.take_along_axis(other,ix,1)
    pair=np.arange(10)^1
    ok=np.minimum(v,v[:,pair])*2>=np.maximum(v,v[:,pair])
    return np.take_along_axis(np.where(ok,o[:,pair],o),rev,1)
def rankings(base,fixed,prior,bonus,local,others,n,m,far):
    """Receiver-by-target-by-rank independent frequencies. Aliases removed upstream."""
    if local.shape!=others.shape or local.shape!=(len(base),10,10):raise ValueError('Invalid vote table')
    near=n[:,None];away=m[:,None]
    x=local.sum(2);y=others.sum(2)
    if np.any((x>near)|(y>away)|(local<0).any(2)|(others<0).any(2)):
        raise ValueError('Invalid frequencies')
    active=far[:,None]&(base>=0)&(x>=3)&(x>=.1*near)
    signal=rate(x,near,y,away,active)
    head=rate(local[:,:,:3].sum(2),near,others[:,:,:3].sum(2),away,active)
    controls=dict(whole=signal,top_three=head,positive=np.maximum(0.,signal),
                  smaller=rate(x,near,y,away,active,6),exchange=rate(x,near,exchange(x,y),away,active))
    z=np.zeros_like(bonus)
    out={}
    for key,value in controls.items():
        out['fixed_'+key]=qualified(base,fixed,z,value)
        out['literal_'+key]=qualified(base,prior,bonus,value)
    out['preserve']=qualified(base,fixed,z,signal,protect=True)
    return out
