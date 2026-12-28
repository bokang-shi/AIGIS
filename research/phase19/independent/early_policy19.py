"""Original 46-candidate earlier role policy plus independently learned history."""
import numpy as np

ARMS=('typed','anonymous','exclude_anonymous','exclude_typed','reassigned')
SCALE=.4
def logp(x):return -np.logaddexp(0.,-x)
def from_log(x):return x-np.log(-np.expm1(x))
def choose(ids,entry,priority):
    assert ids.ndim==2 and ids.shape[1]==46 and ids.min()>=0
    assert (np.diff(np.sort(ids,1),axis=1)>0).all()
    assert entry.shape==priority.shape==ids.shape and np.isfinite(entry).all()and np.isfinite(priority).all()
    j=np.argsort(-entry,axis=1,kind='stable')[:,:10]
    step=np.argsort(-np.take_along_axis(priority,j,axis=1),axis=1,kind='stable')
    return np.take_along_axis(ids,np.take_along_axis(j,step,axis=1),axis=1)
def prior(activation,ranking,boost,measure,sign,ordered):
    value=.5*(from_log(logp(measure)+logp(sign))+ordered)
    return activation+value,ranking+boost+value
def interventions(sign,motion):
    for arm in ARMS:
        active=motion['active__'+arm]
        report=motion['reported__'+arm]
        conditional=motion['signed__'+arm]
        adjustment=logp(sign+conditional)-logp(sign)
        yield arm+'__active',active
        yield arm+'__reported',report
        yield arm+'__measured',adjustment
        yield arm+'__joint_sign',report+adjustment
    yield 'ordinary__active',motion['active__ordinary']
def forecast(ids,previous,motion):
    entry,priority=prior(**previous)
    orders={'integrated':choose(ids,entry,priority)}
    for name,adjustment in interventions(previous['sign'],motion):
        delta=SCALE*adjustment
        assert np.isfinite(delta).all()
        orders[name+'__order']=choose(ids,entry,priority+delta)
        if name.endswith('__active')and name!='ordinary__active':
            orders[name+'__both']=choose(ids,entry+delta,priority+delta)
    return orders
