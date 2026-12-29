"""Score a surprising analogue supported by a dominant related protein on historical H1 lists."""
import sys
import os
import time
import json
import hashlib
from pathlib import Path
import numpy as np

N = 107869
T = 2637
OUT = Path(os.environ['XXII']) / 'results/h1'
SOURCE = Path(os.environ['XX']) / 'competition/response_a'
D = Path(os.environ['XIX']) / 'modern/response01'
PINS = {
    SOURCE/'public.npz': 'aff425ceaa2fc08a9d658244340f3f692f8b817e6182c12b0318b888b166a0f4',
    D/'training.npz': '10d765ea5307adce50d56ffbba27cc46c83cbe554bf09036fe32261ec2d8f189',
    D/'relations.npz': '0e8afde0b9fc667dd5729188df0c896fb0ba1435d2003e30fa2993015f509375',
}
# eligible similarity, minimum support, study ratio, challenger order, receptor mix
RULES = {
    'sibling': (.50, 7, 2.6, 'carry', 'aligned'),
    'sibling_only': (.50, 7, 2.6, 'exclusive', 'aligned'),
    'sibling_order': (.50, 7, 2.6, 'order', 'aligned'),
    'sibling_admit': (.50, 7, 2.6, 'admit', 'aligned'),
    'sibling_permuted': (.50, 7, 2.6, 'carry', 'permuted'),
    'sibling_frequency': (.50, 7, 2.6, 'carry', 'frequency'),
    'sibling_sequence': (.50, 7, 2.6, 'carry', 'sequence'),
    'loose': (.31, 5, 1.8, 'carry', 'aligned'),
    'specific': (.76, 10, 4., 'carry', 'aligned'),
    'displace': (.56, 9, 4., 'exclusive', 'aligned'),
    'broad': (.33, 6, 2.0, 'exclusive', 'aligned'),
    'no_novelty': (.50, 7, 1., 'carry', 'aligned'),
}


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def source():
    assert all(sha(p) == h for p, h in PINS.items())
    with np.load(SOURCE/'public.npz', allow_pickle=False) as x:
        link, accessions, available = x['link'], x['acc'], x['allowed']
        orders, names, guard = x['order'], x['names'].tolist(), x['guard']
    assert orders.shape == (N,22,10) and available[orders].all()
    with np.load(D/'relations.npz') as z:
        assert np.array_equal(accessions.astype(str), z['acc'].astype(str))
        hp, seq = z['biology'], z['sequence']
    with np.load(D/'training.npz') as z:
        pairs = z['records']
    n = np.bincount(pairs[:,1], minlength=len(hp))
    # Shrink away very large ratios for receptors with few historical assays.
    study = np.where(link >= 0, n[link]+24., 24.)
    def expand(x):
        q = x[link]
        q = q/np.linalg.norm(q,axis=1,keepdims=True).clip(.01)
        q[link < 0] = 0.
        return q @ q.T
    mob = expand(hp)
    seq = expand(seq)
    prop = .54*mob+.46*seq
    perm = np.arange(T)
    eligible = np.flatnonzero((link >= 0) & available)
    by_count = eligible[np.argsort(study[eligible],kind='stable')]
    rng = np.random.default_rng(41971)
    for ix in np.array_split(by_count, 18):
        perm[ix] = rng.permutation(ix)
    relation = dict(aligned=prop, sequence=seq, permuted=prop[np.ix_(perm,perm)], frequency=np.ones_like(prop))
    return names, orders, study, relation, guard, link


def assemble(slate, names):
    # Flat sort into unique offers per query, with no use of other queries' frequencies.
    row = np.arange(len(slate))[:,None]
    flat = slate.reshape(len(row),-1)
    key, inverse, votes = np.unique((flat+row*T).ravel(), return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    who = key//T
    start = np.r_[0, np.bincount(who).cumsum()[:-1]]
    slot = np.arange(len(key))-start[who]
    rank = np.bincount(inverse, weights=np.tile(1/np.sqrt(np.arange(1.,11.)),len(row)*len(names)))
    def field(x, fill):
        out = np.full((len(row), slot.max()+1), fill, dtype=x.dtype)
        out[who,slot] = x
        return out
    ids = field((key%T).astype('i2'), -1)
    location = slot[inverse].reshape(slate.shape)
    init = location[:, names.index('risk14')]
    assert np.array_equal(ids[row,init], slate[:,names.index('risk14')])
    return ids, field(votes,0), field(rank,0.), init


def choose(ids, votes, rank, slots, study, relation, guard, link, rule):
    floor, minimum, ratio, action, mode = rule
    i = np.arange(len(ids))
    r = i[:, None]
    top = ids[i,slots[:,0]]
    proximity = relation[mode][top[:,None],ids]
    relative = study[top,None]/study[ids]
    good = (ids >= 0) & (ids != top[:,None]) & (link[ids]>=0) & (link[top,None]>=0)
    good &= (proximity >= floor) & (relative >= ratio) & (votes >= minimum)
    good &= (votes[i,slots[:,0]] >= 16)[:,None] & (~guard.astype(bool))[:,None]
    # A credible top ten candidate has to overcome a stronger exposure-adjusted nomination.
    score = np.log1p(rank)+.52*np.log(relative)+1.65*proximity
    ref = np.log1p(rank[i,slots[:,0]])
    good &= (score >= ref[:,None])
    keep = np.zeros(ids.shape, dtype=bool)
    keep[r,slots] = True
    if action == 'order':
        good &= keep
    if action == 'admit':
        good &= ~keep
    other = (~keep) & (ids>=0)
    challenger = np.argmax(np.where(good, score, -np.inf), axis=1)
    move = good.any(1)
    order = np.zeros(ids.shape)
    order[r,slots] = np.arange(10.,0.,-1.)
    order += np.where(other,.9*rank/22.,0.)
    order[i[move],challenger[move]] = 11. if action != 'admit' else 1.5
    if action == 'exclusive':
        support = other.sum(1) - other[i,challenger]
        drop = move & (support >= 1)
        order[i[drop],slots[drop,0]] = -1.
    out = ids[r,np.argsort(-order, axis=1, kind='stable')[:,:10]]
    assert np.array_equal(out[~move], ids[r,slots][~move])
    assert (out>=0).all() and np.all(np.diff(np.sort(out, axis=1),axis=1)>0)
    return out


def main():
    tag = sys.argv[1]
    dest = OUT/tag
    dest.mkdir(exist_ok=True, parents=True)
    p = dest/'order.npz'
    assert not (dest/'order.json').exists()
    names, orders, study, relation, guard, link = source()
    data = {k:[] for k in RULES}
    for i in range(0, N, 4096):
        part = slice(i,min(i+4096,N))
        fields = assemble(orders[part],names)
        for key,policy in RULES.items():
            data[key].append(choose(*fields,study,relation,guard[part],link,policy))
    initial = orders[:,names.index('risk14')]
    save = {}
    for key, lists in data.items():
        frame = np.concatenate(lists)
        ix = np.flatnonzero((frame != initial).any(1))
        print(key, len(ix))
        save[key] = frame[ix]
        save[key+'__rows'] = ix
    np.savez_compressed(p, **save)
    receipt = dict(sha=sha(p), rules=RULES, pins={k.name:v for k,v in PINS.items()}, source=sha(Path(__file__)),
                   outcomes=False, base='risk14', cohort=N)
    (dest/'order.json').write_text(json.dumps(receipt, sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    main()
