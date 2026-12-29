"""Build the previous receptor-frequency features on the extended offers."""
import numpy as np
import tail_score20 as s
import error_scalar20 as core
from tail_score20 import demand,SIZE


def surface(inputs,chosen):
    """This is tail_score20.prepared evaluated at different target positions."""
    n=len(inputs)
    a=s.probabilities(inputs)
    order=np.argsort(-a,axis=1,kind='stable')
    pos=np.empty_like(order,dtype='i4')
    label=np.arange(n)[:,None]
    np.put_along_axis(pos,order,np.broadcast_to(np.arange(SIZE)[None,:,None],order.shape),axis=1)
    v=a[label,chosen]
    depth=pos[label,chosen].astype('f')
    peaks=a.max(axis=1,keepdims=True)
    local=inputs[label,chosen]
    single=np.concatenate((local,v,np.log1p(depth),np.exp(v),1./(depth+1),v-peaks),axis=-1)
    best=np.take_along_axis(a,order[:,:13],axis=1)
    total=np.sum(np.exp(a),axis=1,keepdims=True,dtype='f8')
    mass=np.exp(v)/total
    rival=np.where(depth==0,best[:,1:2],best[:,:1])
    diversity=(depth[:,:,:s.CAP]<=3).sum(2).astype('f')
    consensus=(depth[:,:,:s.CAP]<12).sum(2).astype('f')
    judgement=np.stack((local[:,:,4]-local[:,:,5],local[:,:,4]-local[:,:,6],
            local[:,:,9]-local[:,:,10],local[:,:,11]-local[:,:,12],
            v[:,:,0]-v[:,:,1],v[:,:,4]-v[:,:,5],v[:,:,4]-v[:,:,6],
            v[:,:,4]-v[:,:,7],v[:,:,0]-v[:,:,7],diversity,consensus),axis=-1)
    ambiguity=np.stack((best[:,0]-best[:,1],best[:,0]-best[:,4],best[:,0]-best[:,12],
                        np.log(total[:,0])-peaks[:,0]),axis=2)
    pooled=np.broadcast_to(ambiguity.reshape(n,1,-1),(n,chosen.shape[1],4*s.NL))
    context=np.concatenate((v-rival,v-best[:,9:10],judgement,pooled,
           -np.log(np.maximum(1.-mass,1.e-9))),axis=-1,dtype='f')
    return core.Result(ids=chosen,mass=v,
          values=np.concatenate((single,context),axis=2,dtype=np.float16))


def prepare(inputs,features,coefficients,moments,reference,*,audit=False):
    frame=s.prepared(inputs)
    prediction=core.predicted(features,coefficients)
    expanded=core.expansion(frame.ids,prediction,moments)
    direct=surface(inputs,expanded.ids)
    np.testing.assert_array_equal(frame.values,direct.values[:,:s.WIDTH])
    if audit:
        np.testing.assert_array_equal(core.predicted(features[:1],coefficients)[0],prediction[0])
        np.testing.assert_array_equal(core.predicted(features[::-1],coefficients)[::-1],prediction)
        np.testing.assert_array_equal(core.predicted(features[[0,0,0]],coefficients),
                                      np.repeat(prediction[:1],3,axis=0))
    if reference is None:
        expanded.direct=direct
    else:
        calibration=reference.project(direct)
        expanded.basic=np.concatenate([direct.values,calibration],axis=2,dtype='f2')
    return expanded

