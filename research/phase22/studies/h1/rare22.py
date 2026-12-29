"""Two support extremes in the existing H1 vocabulary, one protected intervention per group.

A discovery hypothesis may fail by preferring an annotated target implicitly. Ask whether a
dense family of near-clones or an isolated unassayed counterpart merits one personal offer.
All molecules receive ten distinct proteins from the common axis. Pair transfer may introduce
a legal protein that was absent from all previous nominations. It never consults a test assay.
"""
from sibling22 import *

# Family decision, isolated pair treatment, receptor coordinates, degree of prior screening
RULES = {
    'independent': ('none','keep','aligned',2),
    'substitute': ('none','replace','aligned',2),
    'transfer': ('none','introduce','aligned',2),
    'distinct': ('one','none','aligned',2),
    'distinct_protected': ('one','none','aligned',3),
    'complement': ('keep','keep','aligned',2),
    'complement_protected': ('keep','keep','aligned',3),
    'selective': ('one','replace','aligned',2),
    'selective_protected': ('one','replace','aligned',3),
    'selective_familiar': ('one','familiar','aligned',2),
    'selective_recall': ('one','introduce','aligned',2),
    'rescue': ('retain','introduce','aligned',2),
    'null': ('one','replace','permuted',2),
    'sequence': ('one','replace','sequence',2),
    'majority': ('popular','familiar','aligned',2),
}


def context(relation,study,link):
    with np.load(SOURCE/'public.npz') as z:
        allowed = z['allowed'] & (link>=0)
    result = {}
    for method,sim in relation.items():
        matrix = sim.copy()
        matrix[:,~allowed] = -np.inf
        np.fill_diagonal(matrix,-np.inf)
        count = (matrix>=.90).sum(1)
        near = matrix.argmax(1)
        # Mutual, isolated, extremely close representations. Contrast an unseen partner
        # with a substantially annotated one, even if the former was never nominated.
        i = np.arange(T)
        ok = (near[near]==i) & allowed & (count==1) & (count[near]==1)
        ok &= (matrix[i,near]>=.95) & (study[near]==24.) & (study>=104.)
        result[method] = (near,ok,count)
    return result


def choose(ids,votes,rank,slots,study,relation,guard,link,rule,family):
    family_mode,pair,mode,pressure = rule
    near,calibrated,extent = family[mode]
    i = np.arange(len(ids))
    r = i[:,None]
    top = ids[i,slots[:,0]]
    ok = (ids>=0) & (link[ids]>=0)
    inside = np.zeros(ids.shape,dtype=bool)
    inside[r,slots] = True
    base = ids[r,slots]
    val = np.where(ok,.9*rank/22.,-1.)
    val[r,slots] = np.arange(10.,0.,-1.)
    changed = np.zeros(len(i),bool)
    if family_mode!='none':
        sim = relation[mode][top[:,None],ids]
        relative = study[top,None]/study[ids]
        kin = ok & (ids!=top[:,None]) & (sim >= .90) & (votes>=7)
        anchored = (rank[i,slots[:,0]]>=21.999) & (kin.sum(1)>=3)
        anchored &= ((kin & ~inside).sum(1)>=pressure) & (kin.sum(1) >= extent[top])
        possible = kin & (relative>=2.) & anchored[:,None] & ~guard.astype(bool)[:,None]
        pref = .32*np.log1p(rank)+np.log(relative)+.65*np.log((1.005-sim).clip(.004))
        if family_mode=='popular':
            pref = rank
        challenger = np.argmax(np.where(possible,pref,-np.inf),axis=1)
        move = possible.any(1)
        if family_mode in ('one','popular'):
            # One representative only if there is a full complement outside this family.
            kin |= ids==top[:,None]
            move &= (ok & ~kin).sum(1)>=9
            val[move[:,None] & kin] = -2.
        val[i[move],challenger[move]] = 5.5 if family_mode=='retain' else 11.
        changed |= move
    if pair!='none':
        supported = (votes[r,slots]==22) & calibrated[base] & ~guard.astype(bool)[:,None]
        # Prefer the highest consensus opportunity. Never consult other input rows.
        ix = np.argmax(supported, axis=1)
        anchor = base[i,ix]
        extra = near[anchor]
        found = (ids==extra[:,None]).any(1)
        change = supported.any(1) & ~changed
        if pair=='familiar':
            change &= found
        val[change[:,None] & (ids==extra[:,None])] = -2.
        if pair in ('replace','familiar'):
            val[i[change],slots[i[change],ix[change]]] = -2.
        amount = 10.5-ix.astype('d')
        if pair=='introduce':
            amount = np.minimum(5.5,amount)
        # When a sibling was already present, require a full alternative pool.
        active = change & ((val>0).sum(1)>=9)
        ids = np.column_stack([ids,np.where(active,extra,-1)])
        val = np.column_stack([val,np.where(active,amount,-1.)])
        changed |= active
    out = ids[r,np.argsort(-val, axis=1, kind='stable')[:,:10]]
    out[~changed]=base[~changed]
    assert (out>=0).all() and np.all(np.diff(np.sort(out, axis=1),axis=1)>0)
    return out.astype('i2')


def main():
    tag = sys.argv[1]
    dest = OUT/tag
    dest.mkdir(exist_ok=True, parents=True)
    p = dest/'order.npz'
    assert not (dest/'order.json').exists()
    names, orders, study, relation, guard, link = source()
    family = context(relation,study,link)
    data = {k:[] for k in RULES}
    for i in range(0, N, 4096):
        part = slice(i,min(i+4096,N))
        fields = assemble(orders[part],names)
        for key,policy in RULES.items():
            data[key].append(choose(*fields,study,relation,guard[part],link,policy,family))
    initial = orders[:,names.index('risk14')]
    save = {}
    for key, lists in data.items():
        frame = np.concatenate(lists)
        ix = np.flatnonzero((frame != initial).any(1))
        print(key, len(ix))
        save[key] = frame[ix]
        save[key+'__rows'] = ix
    np.savez_compressed(p, **save)
    receipt = dict(sha=sha(p), rules=RULES, pins={k.name:v for k,v in PINS.items()}, source=sha(Path(__file__)), dependencies=sha(Path(__file__).with_name('sibling22.py')),
                   outcomes=False, base='risk14', cohort=N)
    (dest/'order.json').write_text(json.dumps(receipt, sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    main()
