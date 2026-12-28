"""Optional propagation following the signed later-clock molecular service."""
from types import SimpleNamespace as Box
import numpy as np
from threadpoolctl import threadpool_limits
import paired_decisions20 as paired
import two_step20 as transport

peers=paired.peers


def network(f,calibrator,*,compiled=None):
    """Require an aligned role, receptor axis and chemistry-screened positions."""
    paired._valid(f,'later')
    if calibrator.role!=f.role or not np.array_equal(calibrator.axis,f.axis):
        raise ValueError('Unmatched later model or target axis')
    n=len(f.positions)
    if not n:
        return None
    d=peers.controls.direct(f.head,f.names,f.posterior)
    with paired.forecasts.geometry(n,compiled=compiled)as (find,gram):
        context=peers.controls.links.graph(f.fp,f.raw,f.neutral,peers.controls.propose(d['assigned']),
                                          find=find,gram=gram)
    e=peers.descriptors.features(f.fp,d,context)
    contacts,amount=peers.shape(e,n,calibrator.estimates(e.traits))
    report=amount['reports']
    p=d['protein']
    prior,share=peers.aggregate(p,contacts,report)
    front=transport.transition(context.g.omit,context.g.reference,contacts,report)
    np.testing.assert_allclose(front.trust,share,rtol=0,atol=1.e-14)
    return Box(p=p,prior=prior,contact=contacts,report=report,front=front,graph=context.g)


def combine(f,graph):
    out=paired._empty(f.use,f.axis,'later')
    if graph is None:
        return out
    p=graph.p
    a=graph.front
    second=transport.route(a,a)
    moved=transport.advance(p,a,second)
    v=transport.mix(p,a.trust,moved)
    out.voters=len(graph.graph.reference)
    out.orders={'independent':f.axis[peers.ranked(p)],'reports':f.axis[peers.ranked(graph.prior)],
                'relay':f.axis[peers.ranked(v)]}
    out.returned=np.asarray(second.returned)
    out.introduced=np.asarray(second.new)
    out.trust=np.asarray(a.trust)
    for y in out.orders.values():
        if y.shape!=(len(p),10)or not np.isin(y,f.axis).all()or np.any(np.diff(np.sort(y,1))==0):
            raise ValueError('Invalid target orders')
    if out.voters<=2:
        np.testing.assert_array_equal(out.orders['relay'],out.orders['reports'])
    if out.voters<=1:
        np.testing.assert_array_equal(out.orders['relay'],out.orders['independent'])
    return out


def apply(f,calibrator,*,compiled=None):
    """One approved molecular packet and its own later calibration, with no label input."""
    with threadpool_limits(1,user_api='blas'):
        return combine(f,network(f,calibrator,compiled=compiled))


def predict_later(service,smiles,clear,*,batch=16,compiled=None):
    """Use one supplied library. Do not combine roles, sources or approval histories."""
    f=service.molecule.from_strings(smiles,clear,batch=batch,role=service.role)
    return apply(f,service.chooser,compiled=compiled)
