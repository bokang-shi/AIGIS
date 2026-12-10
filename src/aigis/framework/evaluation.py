import numpy as np

def evaluate(rankings, known_targets, *, top_k=10):
    if type(top_k) is not int or top_k <= 0 or set(rankings) != set(known_targets) or not rankings:
        raise ValueError('Use positive K and identical nonempty query populations')
    rows = []
    for query, order in rankings.items():
        truth = set(known_targets[query])
        if not truth or len(order) != len(set(order)): raise ValueError('Truth must be nonempty and rankings unique')
        hits = np.array([t in truth for t in order]); first = np.flatnonzero(hits)
        ap = ((hits.cumsum() / np.arange(1, len(order) + 1)) * hits)[:top_k].sum() / len(truth)
        rows.append({'query': query, 'MAP': float(ap), 'precision': float(hits[:top_k].sum() / top_k),
                     'recall': float(hits[:top_k].sum() / len(truth)), 'MRR': 1 / (first[0] + 1) if len(first) else 0.,
                     'candidate_recall': float(hits.sum() / len(truth)), 'candidate_count': len(order)})
    return {'top_k': top_k, 'queries': len(rows), 'interpretation': 'known-positive retrieval; unrecorded pairs remain unknown',
            'mean': {name: float(np.mean([row[name] for row in rows])) for name in rows[0] if name != 'query'}, 'per_query': rows}
