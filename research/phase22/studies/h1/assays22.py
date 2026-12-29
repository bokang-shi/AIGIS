"""Prior molecular sign distributions as a control on new H1 admissions."""
import lists22 as menus
import rare22 as rare
from sibling22 import *

BIND = 'd3edcabd5c06dda5df281af6c13d53c7edeadcee5e55ea73118c517634f75660'
# Allowed conditional weak mass, minimum agreement, required lower margin,
# relative personal direction and maximum changed positions before transfer.
RUNS = {
    'favourable': (.18,.82,.0,False,1),
    'credible': (.10,.90,.40,False,1),
    'certain': (.05,.97,.85,False,1),
    'strong': (.03,1.,1.15,False,1),
    'opposed': (.28,.70,-.50,True,1),
    'rank': (.21,.72,-.35,True,2),
    'strict': (.14,.83,.05,True,2),
    'soft': (.42,.62,-.70,True,2),
    'order_only': (0.,1.,10.,True,0),
    'no_response': (1.,0.,-30.,False,1),
    'self': (.18,.82,.0,True,1),
}
TREATMENTS = ['control','selective']
FUND = 'risk14'


def load():
    dest = OUT/'response'
    assert sha(dest/'compact.json')==BIND
    info = json.loads((dest/'compact.json').read_bytes())
    assert not info['labels'] and info['axis']==PINS[SOURCE/'public.npz']
    raw=[]
    for key in ('primary','disagreement'):
        path=dest/(key+'.npz')
        assert sha(path)==info['data'][key]
        raw.append(np.load(path)['fields'])
    return np.column_stack(raw).astype('f')


def rerank(p,rule,field):
    upper,agreement,lower,relative,steps=rule
    a,r=p.ids,p.row
    i=r[:,0]
    initial=np.zeros(a.shape,'f')
    initial[r,p.slots]=np.arange(1.,11.)**-.75
    strength=.56*p.trusted+.29*p.safe+.15*(p.rank/22.)
    rating=p.trusted+.04*initial
    # Historically weak effects and dispersion have different interpretations.
    # Test both absolute and current-resident-relative guards on one common proposal.
    score,weak,spread,yes=field.transpose(2,0,1)
    valid=np.isfinite(score)
    risk=np.where(valid,weak,0.)
    margin=np.where(valid,score-spread,0.)
    present=(initial>0)
    offered=np.zeros(a.shape,'i2')
    for k in ('XIX_stringent','XIX_measured'):
        offered[r,menus.position(p,k)]+=1
    available=(a>=0) & ~present & (offered>=1) & (p.votes>=4) & valid
    available &= (risk<=upper) & (yes>=agreement) & (margin>=lower)
    costs=np.maximum(.02,initial*.5+strength*.5)
    gates=strength*(1.+.12*offered)
    protected=np.zeros(a.shape,dtype=bool)
    protected[r,p.slots[:,:4]]=True
    for idx in range(steps):
        burden=present & ~protected
        if relative:
            penalty=costs*np.exp(.6*margin.clip(-2.,2.)-1.2*risk)
            leave=np.argmin(np.where(burden&valid,penalty,np.inf),axis=1)
        else:
            leave=np.argmin(np.where(burden,costs,np.inf),axis=1)
        pool=available.copy()
        if relative:
            pool &= (margin>=margin[i,leave,None]+.24) & (risk<=risk[i,leave,None]-.04)
        enter=np.argmax(np.where(pool,gates,-1.),axis=1)
        add=pool[i,enter] & (gates[i,enter]>=.85*costs[i,leave]) & burden[i,leave]
        present[i[add],enter[add]]=True
        present[i[add],leave[add]]=False
        protected[i,enter]=True
        available[i,enter]=False
    assert (present.sum(1)==10).all()
    return np.argsort(-np.where(present,rating,-1.),axis=1,kind='stable')[:,:10]


def main():
    tag = sys.argv[1]
    dest = OUT/tag
    dest.mkdir(exist_ok=True, parents=True)
    assert not (dest/'order.json').exists()
    names,orders,study,relation,guard,link = source()
    family = rare.context(relation,study,link)
    entries = {}
    base = {}
    for name in RUNS:
        for rule in TREATMENTS:
            key='hybrid_'+name+'_'+rule
            base[key] = 'risk14'
            entries[key] = (name,rule)
    all_fields=load()
    ptr=0
    data = {k:[] for k in entries}
    for start in range(0,N,3072):
        part = slice(start,min(start+3072,N))
        p = menus.metadata(orders[part],names,relation)
        field=np.full((*p.ids.shape,4),np.nan,'f')
        mask=p.ids>=0
        count=int(mask.sum())
        field[mask]=all_fields[ptr:ptr+count]
        ptr+=count
        methods = {}
        methods.update({key:rerank(p,rule,field) for key,rule in RUNS.items()})
        for key,(initial,policy) in entries.items():
            slots = methods[initial]
            if policy=='control':
                x=p.ids[p.row,slots]
            else:
                x=rare.choose(p.ids,p.votes,p.rank,slots,study,relation,guard[part],link,rare.RULES[policy],family)
            assert np.all(np.diff(np.sort(x,axis=1),axis=1)>0) and (x>=0).all()
            data[key].append(x)
    assert ptr==len(all_fields)
    save={}
    for key,parts in data.items():
        frame=np.concatenate(parts)
        mask=np.flatnonzero((frame!=orders[:,names.index(base[key])]).any(1))
        save[key] = frame[mask]
        save[key+'__rows'] = mask
    p=dest/'order.npz'
    np.savez_compressed(p, **save)
    receipt = dict(sha=sha(p),rules=entries,pins={k.name:v for k,v in PINS.items()},
               source=sha(Path(__file__)), dependencies={k:sha(Path(__file__).with_name(k)) for k in ('sibling22.py','rare22.py','lists22.py')},
               response=BIND,recipes=RUNS,outcomes=False,base=base,cohort=N)
    (dest/'order.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print('ISSUED',len(entries),receipt['sha'])


if __name__ == '__main__':
    main()
