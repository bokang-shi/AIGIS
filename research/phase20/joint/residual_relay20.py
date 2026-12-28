"""Transfer a supplied molecular calibration over the fixed shared-report graph."""
from types import SimpleNamespace as Box
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import relay_runtime20 as relay

plan='RESIDUAL_RELAY.md'
ALL=('assigned','count','rotated','rate')
CAP=512


def payload(f,offers,logits,*,width=None):
    if logits.shape!=offers.shape or logits.ndim!=2 or len(logits)!=len(f.positions):
        raise ValueError('Offer IDs and raw molecular margins must align')
    if not np.isfinite(logits).all()or offers.dtype.kind not in 'iu':
        raise ValueError('Invalid molecular margins or offers')
    take=slice(None,width)
    ids=offers[:,take]
    raw=logits[:,take]
    if ids.shape[1]<10 or not np.isin(ids,f.axis).all() or np.any(np.diff(np.sort(ids,1),axis=1)==0):
        raise ValueError('Expected distinct approved Original IDs')
    columns=np.searchsorted(f.axis,ids)
    dist=np.zeros((len(ids),len(f.axis)),'f')
    probabilities=expit(raw.astype('f8'))
    den=probabilities.sum(1)
    if np.any(den<=0.):
        raise ValueError('Empty projected mass')
    dist[np.arange(len(ids))[:,None],columns]=(probabilities/den[:,None]).astype('f')
    original=np.take_along_axis(ids,np.argsort(-raw,axis=1,kind='stable')[:,:10],axis=1)
    return dist,original


def preserve(a,b):
    """Choose a new leader while holding the rest of the receiver's ten."""
    result=b.copy()
    match=b==a[:,0,None]
    good=match.any(1)
    q=np.flatnonzero(good)
    if len(q):
        result[q,0]=a[q,0]
        result[q,1:]=b[q][~match[q]].reshape(len(q),9)
    np.testing.assert_array_equal(np.sort(result,1),np.sort(b,1))
    return result


def apply(f,calibrator,fields,*,controls=False,compiled=None):
    """Use independently released posterior fields and edges, both for this role."""
    with threadpool_limits(1,user_api='blas'):
        z=relay.network(f,calibrator,compiled=compiled)
        if z is None:
            return relay.paired._empty(f.use,f.axis,'later')
        return combine(f,z,fields,controls=controls)


def combine(f,z,fields,*,controls=False):
    if hasattr(fields,'axis') and not np.array_equal(fields.axis,f.axis):
        raise ValueError('Different receptor axes')
    old=z.p
    transport=relay.transport
    a=z.front
    walk=transport.route(a,a)
    voters=len(z.graph.reference)
    output=Box(use=f.use,positions=f.positions,axis=f.axis,voters=voters,clock='later',orders={})
    predictions=output.orders
    assigned,initial=payload(f,fields.offers['assigned'],fields.logits['assigned'])
    assert fields.logits['assigned'].shape==(len(f.positions),112)
    if hasattr(fields,'orders'):
        np.testing.assert_array_equal(initial,fields.orders['assigned'])
    predicted=lambda x:f.axis[relay.peers.ranked(x)]
    def mix(base,message):
        return transport.mix(base,a.trust,message)
    def advance(x):
        return transport.advance(x,a,walk)
    def order(dist,single):
        y=predicted(dist)
        y[a.trust==0]=single[a.trust==0]
        return y
    sent=advance(assigned)
    one=mix(assigned,a.op@assigned)
    two=mix(assigned,sent)
    predictions['assigned']=initial
    predictions['assigned_once']=order(one,initial)
    predictions['assigned_relay']=order(two,initial)
    predictions['assigned_large']=predictions['assigned_relay'if voters>=CAP else'assigned_once']
    original=advance(old)
    prior=mix(old,original)
    predictions['independent']=predicted(old)
    predictions['reports']=predicted(z.prior)
    predictions['relay']=predicted(prior)
    predictions['recipient']=order(mix(assigned,original),initial)
    predictions['speaker']=order(mix(old,sent),predictions['independent'])
    predictions['mixed']=order(.5*(two+prior),initial)
    predictions['leader']=preserve(predictions['assigned_relay'],predictions['relay'])
    fixed=preserve(predictions['relay'],predictions['assigned_relay'])
    absent=fixed[:,0]!=predictions['relay'][:,0]
    fixed[absent,1:]=fixed[absent,:9]
    fixed[:,0]=predictions['relay'][:,0]
    predictions['fixed_first']=fixed
    if controls:
        for name in ('count','rotated','rate','assigned96'):
            key='assigned'if name=='assigned96'else name
            value,solo=payload(f,fields.offers[key],fields.logits[key],width=96 if name=='assigned96'else None)
            if hasattr(fields,'orders'):
                np.testing.assert_array_equal(solo,fields.orders[name])
            predictions[name]=solo
            predictions[name+'_relay']=order(mix(value,advance(value)),solo)
    for key,y in predictions.items():
        if y.shape!=(len(f.positions),10) or not np.isin(y,f.axis).all() or np.any(np.diff(np.sort(y,1),axis=1)==0):
            raise ValueError('Invalid result for '+key)
    if voters<=1:
        np.testing.assert_array_equal(predictions['assigned_relay'],initial)
        np.testing.assert_array_equal(predictions['assigned_once'],initial)
    return output


def predict_later(service,calibration,smiles,clear,*,batch=16,controls=False,compiled=None):
    if calibration.role!=service.role:
        raise ValueError('Different prediction roles')
    f=service.molecule.from_strings(smiles,clear,batch=batch,role=service.role)
    if not len(f.positions):
        return relay.paired._empty(f.use,f.axis,'later')
    fields=calibration.rank(f.fp,f.axis,f.head,f.names,f.posterior)
    return apply(f,service.chooser,fields,compiled=compiled,controls=controls)
