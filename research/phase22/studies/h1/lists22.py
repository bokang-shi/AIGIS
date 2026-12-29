"""Independent ranking from historical nominees. Test the same biological intervention on several menus."""
import rare22 as rare
from sibling22 import *
from types import SimpleNamespace

BASES = ('risk14','XIX_measured','XIX_stringent','XIX_recovery','XIX_balanced','balanced','leader','first_bio')
RUNS = {
    'front': (0, 0., 0.),
    'safe': (1, 0., 0.),
    'safe_hybrid': (1, .27, .28),
    'broad': (1, .48, .18),
    'budget': (1, .20, .62),
    'agreement': (1, .48, .65),
    'diverse': (1, .30, .98),
    'dispersed': (1, .52, 1.55),
    'nonredundant': (1, .45, 4.),
    'conservative': (2, .25, .55)
}
TREATMENTS = ['control','selective']
FUND = 'risk14'


def position(p, name):
    return p.loc[:,p.names.index(name)]


def metadata(slate,names,relation):
    ids,votes,rank,slots = assemble(slate,names)
    row = np.arange(len(ids))[:,None]
    locate = np.zeros((len(ids),T+1),'i2')
    locate[row,ids] = np.arange(ids.shape[1])
    loc = locate[np.arange(len(ids))[:,None,None],slate]
    assert np.array_equal(ids[np.arange(len(ids))[:,None,None],loc],slate)
    # Alternative votes. Treat algorithm families equally, not as independent observations.
    def aggregate(names0):
        out = np.zeros(ids.shape,'f')
        for key in names0:
            out[row,loc[:,names.index(key)]] += (np.arange(1.,11.)**-.78)/len(names0)
        return out
    trusted = .56*aggregate(['XIX_balanced','XIX_measured','XIX_recovery','XIX_stringent'])
    trusted += .44*aggregate(['ascent','balanced','first_bio','first_stage','leader','measured','relay','flagship'])
    safe = aggregate(['risk14','XIX_measured','XIX_stringent'])
    # Diversity pressure only below the first three. Study the effect of changing
    # one part of the decision and leave all receiving annotations unused.
    return SimpleNamespace(ids=ids,votes=votes,rank=rank,slots=slots,row=row,loc=loc,
                           names=names,trusted=trusted,safe=safe,relation=relation['aligned'])


def rerank(p, rule):
    mode,mix,cost = rule
    a,i = p.ids, p.row
    prior = np.zeros(a.shape, 'f')
    prior[i,p.slots] = np.arange(1.,11.)**-.8
    stable = .53*p.trusted+.47*p.safe
    fresh = (1.-mix)*prior+mix*stable
    # Within-membership reordering is a separate control.
    if mode==0:
        z = np.where(prior>0,p.trusted+.01*prior,-1.)
        return np.argsort(-z,axis=1,kind='stable')[:,:10]
    eligible = (a>=0)&(p.votes>=2)
    eligible |= prior>0
    # The first three identities come from the original method, but their
    # order may follow the independent consensus of earlier programmes.
    front = p.slots[:,:3]
    best = np.argsort(-p.trusted[i,front],axis=1,kind='stable')
    slots = p.slots.copy()
    slots[:,:3] = np.take_along_axis(front,best,axis=1)
    if mode == 2:
        slots[:,:3] = front
    eligible[i,front] = False
    if cost==0. and mix==0.:
        return slots
    sim = np.zeros(a.shape, 'f')
    for j in range(10):
        if j>=3:
            conflict = np.clip((sim-.70)/.29,0.,1.)**2
            # A proposal supported by several stringent policies can survive redundancy.
            utility = np.log(.012+fresh) - cost*conflict*(1.-np.minimum(.72,p.safe*2.))
            win = np.argmax(np.where(eligible,utility,-np.inf),axis=1)
            slots[:,j] = win
            eligible[i[:,0],win] = False
        sim = np.maximum(sim,p.relation[a[i,slots[:,j:j+1]],a])
    return slots


def main():
    tag = sys.argv[1]
    dest = OUT/tag
    dest.mkdir(exist_ok=True, parents=True)
    assert not (dest/'order.json').exists()
    names,orders,study,relation,guard,link = source()
    family = rare.context(relation,study,link)
    entries = {}
    base = {}
    for first in BASES:
        for rule in TREATMENTS:
            key='prior_'+first+'_'+rule
            base[key] = first
            entries[key] = (first,rule)
    for name in RUNS:
        for rule in TREATMENTS:
            key='hybrid_'+name+'_'+rule
            base[key] = FUND
            entries[key] = (name,rule)
    data = {k:[] for k in entries}
    for start in range(0,N,3072):
        part = slice(start,min(start+3072,N))
        p = metadata(orders[part],names,relation)
        methods = {key:position(p,key) for key in BASES}
        methods.update({key:rerank(p,rule) for key,rule in RUNS.items()})
        for key,(initial,policy) in entries.items():
            slots = methods[initial]
            if policy=='control':
                x=p.ids[p.row,slots]
            else:
                x=rare.choose(p.ids,p.votes,p.rank,slots,study,relation,guard[part],link,rare.RULES[policy],family)
            assert np.all(np.diff(np.sort(x,axis=1),axis=1)>0) and (x>=0).all()
            data[key].append(x)
    save={}
    for key,parts in data.items():
        frame=np.concatenate(parts)
        mask=np.flatnonzero((frame!=orders[:,names.index(base[key])]).any(1))
        save[key] = frame[mask]
        save[key+'__rows'] = mask
    p=dest/'order.npz'
    np.savez_compressed(p, **save)
    receipt = dict(sha=sha(p),rules=entries,pins={k.name:v for k,v in PINS.items()},
               source=sha(Path(__file__)), dependencies={k:sha(Path(__file__).with_name(k)) for k in ('sibling22.py','rare22.py')},
               recipes=RUNS,outcomes=False,base=base,cohort=N)
    (dest/'order.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print('ISSUED',len(entries),receipt['sha'])


if __name__ == '__main__':
    main()
