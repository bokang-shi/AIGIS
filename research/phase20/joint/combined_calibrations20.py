"""Optional later Original ensemble for offline research on approved inputs.

Each calibration is aligned by target ID before equal averaging. The isolated
method never consults peer predictions. The joint result also uses the fixed
shared-report graph over the single supplied library.
"""
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
import residual_relay20 as molecular


def distribution(features, projection, kernel):
    """Return one distribution per approved molecule, in ascending target order."""
    f = features
    axis = np.asarray(f.axis)
    if axis.shape != (2117,) or axis.dtype.kind not in 'iu' or np.any(axis[1:] <= axis[:-1]):
        raise ValueError('Use the sorted Original protein axis')
    if axis.min() < 0 or axis.max() >= 2637:
        raise ValueError('Unsupported target ID')
    offers = []
    values = []
    for estimate in (projection, kernel):
        if hasattr(estimate, 'axis') and not np.array_equal(estimate.axis, axis):
            raise ValueError('Mismatched target axis')
        ids = estimate.offers['assigned']
        margins = estimate.logits['assigned']
        if ids.shape != (len(f.positions), 112):
            raise ValueError('Require 112 calibrated offers per approved molecule')
        table, ten = molecular.payload(f, ids, margins)
        if hasattr(estimate, 'orders') and not np.array_equal(estimate.orders['assigned'], ten):
            raise ValueError('The molecular order is inconsistent with the supplied evidence')
        offers.append(ids)
        values.append(table)
    if not np.array_equal(offers[0][:, :96], offers[1][:, :96]):
        raise ValueError('The two estimates must share the same ordered core')
    return .5 * (values[0] + values[1])


def independent(features, projection, kernel):
    """Combine only each molecule's own calibrated offers."""
    mean = distribution(features, projection, kernel)
    return features.axis[molecular.relay.peers.ranked(mean)]


def combine(features, projection, kernel, graph=None):
    """Evaluate the submitted distributions with an optional graph from this same batch."""
    f = features
    mean = distribution(f, projection, kernel)
    rank = molecular.relay.peers.ranked
    orders = {'average_independent': f.axis[rank(mean)]}
    voters = None
    if graph is not None:
        front = graph.front
        route = molecular.relay.transport
        voters = len(graph.graph.reference)
        if len(front.trust) != len(f.positions):
            raise ValueError('Inconsistent graph and approved molecules')
        messages = route.advance(mean, front, route.route(front, front))
        joint = f.axis[rank(route.mix(mean, front.trust, messages))]
        if not np.array_equal(joint[front.trust == 0], orders['average_independent'][front.trust == 0]):
            raise ValueError('A disconnected molecule received evidence')
        orders['average_joint'] = joint
    return SimpleNamespace(orders=orders, positions=f.positions, use=f.use, axis=f.axis,
                           voters=voters, clock='later')


def predict_later(service, projection, kernel, guard, smiles, clear, *, joint=True,
                  batch=16, compiled=None):
    """Evaluate a fresh approved request using the released later models.

    The caller must already check the raw and neutral identities against the
    applicable history. The additional guard screens the development training
    bank. A failed clearance never returns a recommendation or contributes a
    vote. Set joint=False to skip construction of any graph.
    """
    import forecast_service20 as forecasts
    api = molecular.relay
    if service.role != kernel.role or projection.role != service.role:
        raise ValueError('Mismatched model omissions')
    words = list(smiles)
    flags = np.asarray(clear)
    if flags.dtype != np.bool_ or flags.shape != (len(words),) or not words:
        raise ValueError('One Boolean permission is required for each molecule')
    fp = service.molecule.generator.chemistry(words)
    raw, neutral = forecasts.aliases.keys(words, fp)
    approved = guard.check(raw, neutral, fp, flags) & kernel.clear(fp)
    if np.any(approved & ~flags):
        raise ValueError('Invalid identity clearance')
    f = service.molecule.from_strings(words, approved, batch=batch, role=service.role)
    if not len(f.positions):
        return api.paired._empty(f.use, f.axis, 'later')
    if np.any(f.use & ~approved) or not np.array_equal(fp[f.positions], f.fp):
        raise ValueError('Inconsistent chemistry or approval')
    with threadpool_limits(1, user_api='blas'):
        older = projection.rank(f.fp, f.axis, f.head, f.names, f.posterior)
        newer = kernel.rank(f.fp, f.axis, f.head, f.names, f.posterior)
        graph = api.network(f, service.chooser, compiled=compiled) if joint else None
        return combine(f, older, newer, graph)
