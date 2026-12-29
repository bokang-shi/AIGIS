"""Omitted-series calibration of response probabilities on a fixed prior ten.

This inference-only module takes model raw response heads and prior positions.
No role, group or molecule metadata is a predictor. The optional replay uses
the score for each originally addressed receptor only when all ten survive.
Input codes always describe proteins, not signs. Both inputs must be the same
prediction mode. The Independent Prediction path uses no peer data.
"""
import numpy as np
from scipy.special import expit
KEYS=('preference','weak','active')

def channels(heads):
    """Convert n by ten by detectors by eight raw response heads to a design."""
    v=np.asarray(heads,np.float32)
    if v.shape[1]!=10 or v.shape[-1]!=8 or v.ndim!=4 or not np.isfinite(v).all():
        raise ValueError('nonfinite values or unfamiliar response shape')
    r,a,s,r2,a2,s2,dose,_=np.moveaxis(v,-1,0)
    signed=s+.40*dose
    values=[]
    # Each channel retains smooth saturation and selected raw margins.
    for x in (r,r2,a,a2,signed,s2,dose):
        y=np.mean(x,axis=2)
        values.extend((y,np.std(x,axis=2),y-y.mean(1,keepdims=True),y-y[:,[0]]))
    for x in (expit(r),expit(r2),expit(signed),expit(s2)):
        y=x.mean(2);values.extend((y,y-y.mean(1,keepdims=True),np.max(y,axis=1,keepdims=True)-y))
    for x in (r,r2,signed,s2,dose):
        values.extend((x[:,:,0],x[:,:,-1],np.max(x,axis=2)-np.min(x,axis=2)))
    exposure=expit(.5*r+.5*r2);polarity=expit(.76*signed+.24*s2)
    values.extend(((exposure*polarity).mean(2),(exposure*(1-polarity)).mean(2)))
    x=np.stack(values,axis=2)
    n=len(v);rank=np.broadcast_to(np.arange(1,11,dtype='f'),(n,10))
    relative=np.stack((1/rank,np.log(rank),rank==1,rank==2,rank==3,rank<=5),axis=2)
    centered=x[:,:,[0,8,16,20,22,24,27,35,39,55,56]]
    final=np.concatenate((relative,x,centered/np.sqrt(rank[:,:,None])),axis=2)
    assert np.isfinite(final).all()
    return final

def issue(x,stats,coef):
    if stats.shape!=(2,x.shape[-1]) or coef.shape!=(x.shape[-1]+1,len(KEYS)):
        raise ValueError('incompatible calibration model')
    y=np.clip((x.astype('f8')-stats[0])/stats[1],-8.,8.)
    z=expit(y@coef[1:]+coef[0])
    return dict(zip(KEYS,np.moveaxis(z,-1,0)))

def reindex(target,current,scores):
    """Retain rows with ten identical addresses even if their ordering changed."""
    good=np.all(np.sort(target,axis=1)==np.sort(current,axis=1),axis=1)
    index=(current[:,:,None]==target[:,None,:]).argmax(2)
    if not np.all(np.take_along_axis(target[good],index[good],axis=1)==current[good]):
        raise ValueError('invalid target addressing')
    return good,{key:np.take_along_axis(scores[key],index,axis=1)for key in KEYS}

def propose(target,current,scores,weak_charge=.16,friction=.02,depth=7):
    same,p=reindex(target,current,scores)
    score=.55*p['preference']+.45*p['active']-weak_charge*p['weak']
    # One exchange between positions 2–3 and 4–depth on the current prior.
    order=current.copy()
    i=np.arange(len(order))
    old=1+np.argmin(score[:,1:3]+friction*np.array([.6,0.]),axis=1)
    new=3+np.argmax(score[:,3:depth]-friction*np.log(np.arange(1,depth-2)),axis=1)
    gain=score[i,new]-score[i,old]
    net=p['weak'][i,old]-p['weak'][i,new]
    accepted=same&(net>0)&(gain>friction*(1+np.log(new-old)))
    k=i[accepted];a=old[k];b=new[k]
    order[k,a]=current[k,b];order[k,b]=current[k,a]
    if not np.array_equal(np.sort(current,axis=1),np.sort(order,axis=1)) or not np.array_equal(current[:,0],order[:,0]):
        raise ValueError('protected ranking altered')
    return order
