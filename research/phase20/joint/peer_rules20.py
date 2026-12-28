"""Reference Joint rules on any complete rank list or common score matrix.

Supply one list per molecule and one precomputed graph for this supplied
library. These functions have no study, assay or benchmark identifiers.
"""
from types import SimpleNamespace as Box
import numpy as np
from scipy.sparse import csr_matrix, diags

RULES = ('molecular','plain','presence','weighted','random','restart','frequency','four','four_random')
DENSE = ('scores_equal','scores_weighted','scores_random','scores_four','scores_four_random')


def matrices(owner, bucket, eligible, edge, weight, exposure, representatives, seed=193311):
    n = len(eligible)
    rows = np.flatnonzero(eligible)
    n_unit, k = edge.shape
    if n != n_unit or edge.shape != weight.shape or np.any((exposure < 0) | (exposure > 1)):
        raise ValueError('Graph dimensions')
    if np.any(edge[~eligible] != -1) or np.any(weight[~eligible] != 0.) or np.any(exposure[~eligible]):
        raise ValueError('Blocked voter')
    peer = edge[rows]
    weights = weight[rows].astype('f8')
    if peer.size:
        if (peer < 0).any() or (~eligible[peer]).any():
            raise ValueError('Missing voter')
        if (owner[rows,None] == owner[peer]).any() or (bucket[rows,None] != bucket[peer]).any():
            raise ValueError('Own identity or different library')
        if (np.diff(np.sort(owner[peer], axis=1), axis=1) == 0).any():
            raise ValueError('Duplicated voter')
        np.testing.assert_allclose(weights.sum(1),1.,atol=2.e-6)
    # Distinct non-self offsets in canonical order preserve speaker multiplicity,
    # observed degree and all individual coefficients, not chemistry.
    random = np.empty_like(peer)
    if k:
        for unit in np.unique(bucket):
            candidates = representatives[(bucket[representatives]==unit) & eligible[representatives]]
            items = np.flatnonzero(bucket[rows]==unit)
            if not len(items):
                continue
            if len(candidates) <= k:
                raise ValueError('Too few distinct owners')
            rank = np.full(n,-1,dtype='i4')
            rank[owner[candidates]] = np.arange(len(candidates))
            centers = rank[owner[rows[items]]]
            assert np.all(centers>=0)
            rng = np.random.default_rng(seed)
            shifts = rng.choice(np.arange(1,len(candidates)), k, replace=False)
            random[items] = candidates[(centers[:,None]+shifts) % len(candidates)]
        assert (owner[random] != owner[rows,None]).all()
        assert (bucket[random] == bucket[rows,None]).all()

    def make(v, indices):
        matrix = csr_matrix((v.ravel(),(np.repeat(rows,k),indices.ravel())),shape=(n,n))
        matrix.sort_indices()
        return matrix
    weighted = make(weights,peer)
    two = (weighted @ weighted).tocoo()
    keep = owner[two.row] != owner[two.col]
    walk = csr_matrix((two.data[keep],(two.row[keep],two.col[keep])),shape=(n,n))
    mass = np.asarray(walk.sum(1)).ravel()
    walk = diags(1. / np.where(mass>0,mass,1.)) @ walk + diags((mass==0).astype('f8')) @ weighted
    return Box(owner=owner, bucket=bucket, eligible=eligible, rep=representatives, dose=exposure.astype('f8'),
               direct=make(np.ones_like(weights),peer), local=weighted,
               random=make(weights,random), walk=.5 * (weighted+walk))


def compact(order, targets):
    if order.ndim != 2 or order.shape[1] != 10 or order.dtype.kind not in 'ui':
        raise ValueError('Ten integer targets required')
    if len(targets) < 10 or np.any(np.diff(targets)<=0):
        raise ValueError('Target IDs must be sorted and unique')
    code = np.searchsorted(targets, order)
    if (code >= len(targets)).any() or not np.array_equal(targets[code],order):
        raise ValueError('Outside eligible vocabulary')
    if not np.all(np.diff(np.sort(code,axis=1),axis=1)>0):
        raise ValueError('Duplicated address')
    return code


def sorted_ten(scores, previous):
    """Descending score then prior membership/order then original target ID."""
    n, p = scores.shape
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite evidence')
    if p < 10:
        raise ValueError('Vocabulary less than ten')
    size = min(p,11)
    small = np.argpartition(-scores,size-1,axis=1)[:,:size]
    tie = np.full((n,p),10,'i1')
    tie[np.arange(n)[:,None],previous]=np.arange(10)
    values = np.take_along_axis(scores,small,axis=1)
    pr = np.take_along_axis(tie,small,axis=1)
    win = np.lexsort((small,pr,-values),axis=1)
    result = np.take_along_axis(small,win[:,:10],axis=1)
    if size == 11:
        cut = np.take_along_axis(values,win[:,9:11],axis=1)
        on_boundary = cut[:,0] == cut[:,1]
        if on_boundary.any():
            result[on_boundary] = np.lexsort((tie[on_boundary], -scores[on_boundary]),axis=1)[:,:10]
    return result


def _resolve(order, targets, graph, code, changes, prior, opportunity, amount, block=256):
    n = len(order)
    for lo in range(0,n,block):
        j = slice(lo,min(lo+block,n))
        if callable(opportunity):
            value = opportunity(j)
        else:
            value = opportunity[j]
            if isinstance(value,csr_matrix):
                value = value.toarray()
        base = prior[j]
        if isinstance(base,csr_matrix):
            base = base.toarray()
        multiplier = amount[j,None] if isinstance(amount,np.ndarray) else amount
        score = base + value*multiplier
        changes[j] = targets[sorted_ten(score,code[j])]
    changes[~graph.eligible] = order[~graph.eligible]
    return changes


def ranked(order, targets, graph, rules=RULES):
    """Sparse ranked inputs only. Unlisted targets have zero voting mass."""
    code = compact(order,targets)
    n = len(order)
    val = np.arange(1.,11.)**-1.2
    prior = csr_matrix((np.tile(val,n),(np.repeat(np.arange(n),10),code.ravel())),shape=(n,len(targets)))
    prior.sort_indices()
    ans = {}
    if 'molecular' in rules:
        ans['molecular'] = order.copy()
    for name in rules:
        if name == 'molecular':
            continue
        if name == 'presence':
            # One vote per displayed item regardless of its original position.
            unit = prior.copy()
            unit.data[:] = 1.
            x = graph.local @ unit
        elif name == 'frequency':
            # Other owners in the same submitted library contribute once each.
            allowed = graph.rep[graph.eligible[graph.rep]]
            row = graph.bucket
            labels, part = np.unique(row, return_inverse=True)
            part = part.ravel()
            p = part[allowed]
            agg = csr_matrix((np.ones(len(allowed)),(p,allowed)),shape=(len(labels),n))
            count = np.asarray(agg.sum(1)).ravel()
            total = (agg @ prior).toarray()
            rep = np.zeros(n,'i4')
            rep[graph.owner[allowed]]=allowed
            def x(j):
                out = total[part[j]] - prior[rep[graph.owner[j]]].toarray()
                return out / np.maximum(1.,count[part[j],None]-1.)
        else:
            mat = {'plain':graph.direct,'weighted':graph.local,'random':graph.random,'restart':graph.walk,
                   'four':graph.local,'four_random':graph.random}[name]
            x = mat @ prior
        dose = 1. if name=='plain' else (4. if name.startswith('four') else 1.) * graph.dose
        ans[name] = _resolve(order,targets,graph,code,np.empty_like(order),prior,x,dose)
    return ans


def dense(order, targets, graph, scores, rules=DENSE):
    """Same comparison using complete dense per-protein forecasts where available."""
    if scores.shape != (len(order),len(targets)) or not np.isfinite(scores).all():
        raise ValueError('Full scores required')
    code = compact(order,targets)
    ans = {}
    for key in rules:
        mat = {'scores_equal':graph.direct,'scores_weighted':graph.local,'scores_random':graph.random,
               'scores_four':graph.local,'scores_four_random':graph.random}[key]
        # Keep the full target axis. Only materialise the current score block.
        def value(j):
            return mat[j] @ scores
        dose = 1. if key=='scores_equal' else (4. if key.startswith('scores_four') else 1.) * graph.dose
        ans[key] = _resolve(order,targets,graph,code,np.empty_like(order),scores,value,dose)
    return ans
