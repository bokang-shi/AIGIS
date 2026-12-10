"""Candidate generation is independent of ranking and final output budget K."""
def expand_candidates(base, routes, *, additions=3, matched=True):
    if type(additions) is not int or additions < 0 or not routes:
        raise ValueError('Supply nonempty routes and a nonnegative additions budget')
    if any(set(route) != set(base) for route in routes.values()):
        raise ValueError('Every route must explicitly include every query, including zero-evidence cases')
    result = {name: {} for name in routes}; accounting = []
    for query, original in base.items():
        if len(original) != len(set(original)): raise ValueError('Duplicate original candidate')
        known = set(original); proposals = {}
        for name, route in routes.items():
            proposals[name] = list(dict.fromkeys(t for t in route[query] if t not in known))[:additions]
        shared = min(map(len, proposals.values())) if matched else None
        for name, proposed in proposals.items():
            selected = proposed[:shared] if matched else proposed
            result[name][query] = list(original) + selected
            accounting.append({'query': query, 'route': name, 'actual_additions': len(selected)})
    return result, accounting
