"""Research transfer of a held-role Joint posterior to precomputed ligand evidence.

No molecule- or outcome-lookup table is used here. The caller supplies an
owner-filtered library with at least 29 owners, independent forecasts in
one of the documented scales, an ordered 32-target molecular proposal,
four sets of 28 chemical neighbours with similarities, the historical
12-owner neighbours, static priors and compatible LightGBM boosters.
The two stages separate unlabelled chemistry from learned evidence.
"""
from types import SimpleNamespace as NS

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.special import expit

S = 2117
EDGE_VIEWS = ("hybrid", "pair", "atomic", "fragments")
HEADS = ("active", "mass", "weak", "report")


def take(x, idx):
    return np.take_along_axis(x, idx, axis=1)


def eq(a, b):
    np.testing.assert_array_equal(a, b)


def order(x, k=10):
    return np.argsort(-x, axis=1, kind="stable")[:, :k]


def compressed(i,x,n):
    return csr_matrix((x.ravel(),(np.broadcast_to(np.arange(n)[:,None],i.shape).ravel(),i.ravel())),shape=(n,n))
def _communities(d):
    which=d['rep'];n=len(which)
    assert np.unique(d['owner'][which]).size==n
    own={identifier:j for j,identifier in enumerate(d['owner'][which])}
    slots=np.array([own[v]for v in d['owner']],'i4')
    lookup=np.full(len(slots),-1,'i4');lookup[which]=np.arange(n)
    base=csr_matrix((n,n),dtype='f')
    for name,floor,weight in [('hybrid',.17,.40),('pair',.34,.18),('atomic',.18,.18),('fragments',.12,.24)]:
        v=d[name+'_similarity'][which].astype('f')
        links=lookup[d[name][which]]
        assert (links>=0).all()and (links!=np.arange(n)[:,None]).all()
        peak=v[:,:1]
        affinity=(np.maximum(v-floor,0.)/(1.-floor))**1.75
        affinity*=np.exp((v-peak)/(.10+.10*peak))
        adjacency=compressed(links,affinity,n)
        # An unreciprocated edge remains available, but is discounted.
        union=adjacency.maximum(adjacency.T)
        mutual=adjacency.minimum(adjacency.T)
        use=(.25*union+.75*mutual).tocsr();use.eliminate_zeros()
        base=base+weight*use
    graph=nx.from_scipy_sparse_array(base)
    density=base.sum(1).A1
    count=np.diff(base.indptr)
    info={}
    tables={}
    for resolution in [.40,10.,48.]:
        clusters=nx.community.louvain_communities(graph,weight='weight',resolution=resolution,seed=90071,threshold=1.e-6)
        index=np.full(n,-1,'i4')
        for j,c in enumerate(clusters):index[list(c)]=j
        assert index.min()==0
        freq=np.bincount(index)
        tag='r'+str(int(resolution*100))
        info[tag]=dict(communities=len(freq),sizes=np.percentile(freq[index],[1,10,25,50,90,99,100]).tolist(),
            isolated=int((freq==1).sum()))
        tables[tag]=index[slots]
    return dict(slots=slots,representative=which,density=density[slots],degree=count[slots],q=d['q'],
            ptr=base.indptr,other=base.indices,weight=base.data,**tables),info

def _local(x, pair_edges, previous):
    q=x['q'];slot=x['slots'];rep=x['representative'];n=len(q);r=len(rep)
    eq(slot[rep],np.arange(r))
    send=csr_matrix((np.ones(r,'f'),(np.arange(r),rep)),shape=(r,n))
    route=send[slot]
    adj=csr_matrix((x['weight'],x['other'],x['ptr']),shape=(r,r))
    edges={'community':adj[slot]@send}
    for key,name in [('r4800','tight'),('r1000','balanced'),('r40','diffuse')]:
        raw=x[key][rep];source=np.arange(r)
        address=csr_matrix((np.ones(r,'f'),(source,raw)),shape=(r,int(raw.max()+1)))
        spread=address@address.T
        edges[name]=spread[slot]@send-route
    edges['atomic']=compressed(pair_edges[:,:22],np.ones((n,22),'f'),n)
    edges['historical']=compressed(previous,np.ones((n,12),'f'),n)
    groups={}
    for name,a in edges.items():
        a=a.tocsr();a.eliminate_zeros();a.sum_duplicates()
        assert (a.data>=0.).all()
        i,j=a.nonzero()
        assert np.all(slot[i]!=slot[j])and np.all(np.isin(j,rep))
        size=a.sum(1).A1
        use=diags(1./np.where(size>0.,size,1.))@a
        assert np.max(np.abs(use.sum(1).A1-(size>0)))<.001
        groups[name]=NS(route=use.tocsr(),size=np.diff(a.indptr),total=size)
    return NS(q=q,n=n,groups=groups,rep=rep,slot=slot,density=x['density'],degree=x['degree'])
def matrix(index,values,n):
    y=np.zeros((n,S+1),'f')
    y[np.arange(n)[:,None],index]=values
    y[:,S]=0.
    return y

def _propose(x,d,names,graph_votes,retained=16,extra=6):
    q=x.q;n=len(q);own=d.target[q]
    upper=take(own,d.sequence[q,:retained])
    assert (upper<S).all()
    a=matrix(own,d.values['active'][q],n)
    v=matrix(own,d.values['rank'][q],n)
    aggregate=np.zeros_like(a)
    direct={}
    for tag in names:
        route=x.groups[tag].route
        candidate=route@a+.55*(route@v)
        aggregate+=candidate
        direct[tag]=order(candidate+.12*a).astype('i2')
    pooled=aggregate/len(names)
    direct['consensus']=order(pooled+.12*a).astype('i2')
    direct['personal']=upper[:,:10].copy()
    pos=np.arange(n)[:,None]
    ban=pooled.copy();ban[pos,upper]=-1.;ban[:,S]=-2.
    # Fill remaining zero-score slots only from the held-independent list.
    ban+=v*.0002+a*.0001
    selected=order(ban,extra)
    panel=np.column_stack([upper,selected])
    offer=graph_votes[q]
    assert (offer<S).all()
    overlap=(offer[:,:,None]==panel[:,None,:]).any(2)
    candidate=np.argsort(overlap,kind='stable',axis=1)[:,:extra]
    panel=np.column_stack([panel,take(offer,candidate)]).astype('i2')
    assert np.all(np.diff(np.sort(panel),axis=1)>0)and (panel<S).all()
    return panel,direct
def _project(x,d,graph_votes):
    q=x.q;n=len(q)
    names=('historical','atomic','community','tight','balanced','diffuse')
    panel,votes=_propose(x,d,names,graph_votes)
    i=np.arange(n)[:,None]
    primary=d.target[q]
    order_graph=np.where(panel[:,:,None]==graph_votes[q,None,:],np.arange(1,33),33).min(2)
    t=panel.shape[1];w=np.arange(t)[None]
    groups={};fields=[]
    def put(name,value):
        fields.append(name)
        groups[name]=np.broadcast_to(np.asarray(value,'f'),(n,t)).astype('f2')
    put('assigned',w);put('proposed',w>=16)
    put('graph',order_graph);put('density',x.density[:,None]);put('degree',x.degree[:,None])
    for tag,support in x.groups.items():
        put(tag+'_size',support.size[:,None]);put(tag+'_volume',support.total[:,None])
    for title,calibration in d.values.items():
        source=matrix(primary,calibration[q],n)
        own=source[i,panel]
        put('self_'+title,own)
        if title=='conditional':continue
        global_rate=(source[x.rep].sum(0)[panel]-source[x.rep[x.slot,None],panel])/(len(x.rep)-1)
        global_rate=global_rate.clip(min=0.)
        if title in ('active','report','primary','rank'):put('background_'+title,np.log(global_rate+1.e-5))
        for tag,scope in x.groups.items():
            if title=='candidate'and tag not in ('community','balanced'):continue
            received=(scope.route@source)[i,panel]
            put(tag+'_'+title,received)
            if title in ('active','report','rank'):
                put(tag+'_'+title+'_gain',np.log((received+.0001)/(global_rate+.0001)))
                put(tag+'_'+title+'_gap',received-received.max(1,keepdims=True))
        if title=='report':
            for tag in ('community','balanced','diffuse'):
                second=(x.groups[tag].route@np.square(source))[i,panel]
                mu=groups[tag+'_report'].astype('f')
                put(tag+'_spread',np.sqrt(np.maximum(0.,second-mu**2)))
    for tag in names:
        def val(f):return groups[tag+'_'+f].astype('f')
        mu=val('report');joint=val('contact')
        put(tag+'_polarity',(joint+.005)/(mu+.01))
        put(tag+'_weak',mu-joint)
        put(tag+'_shift',val('active')-groups['self_active'].astype('f'))
    array=np.stack([groups[k]for k in fields],2)
    assert np.isfinite(array).all()
    return panel,array,fields,votes

def prepare(owner, representative, edges, similarity, previous):
    """Materialize peer routes once from the eligible chemistry only.

    owner is one identity per submitted row. representative selects the
    canonical row for each owner, in deterministic owner order. Each edge
    matrix contains row numbers of other canonical owners. All submitted
    rows must already have passed identity and eligibility checks.
    """
    owner, representative = np.asarray(owner), np.asarray(representative)
    n = len(owner)
    selected = np.unique(owner)
    if (owner.shape != (n,) or len(selected) < 29 or representative.shape != selected.shape
            or representative.dtype.kind not in "iu" or representative.min() < 0
            or representative.max() >= n or not np.array_equal(np.unique(owner[representative]), selected)):
        raise ValueError("one representative required for each eligible owner")
    bank = dict(q=np.arange(n), rep=representative, owner=owner)
    for view in (*EDGE_VIEWS, "historical"):
        cols = 12 if view == "historical" else 28
        j = np.asarray(previous if view == "historical" else edges[view])
        if (j.shape != (n, cols) or j.dtype.kind not in "iu" or j.min() < 0 or j.max() >= n
                or not np.isin(j, representative).all() or (owner[j] == owner[:, None]).any()
                or (np.diff(np.sort(j, axis=1), axis=1) == 0).any()):
            raise ValueError("invalid or repeated vote")
        bank[view] = j
        if view != "historical":
            values = np.asarray(similarity[view])
            if values.shape != j.shape or not np.isfinite(values).all() or (values < 0).any() or (values > 1.).any():
                raise ValueError("invalid similarity")
            bank[view + "_similarity"] = values
    matrix0, info = _communities(bank)
    return _local(matrix0, bank["pair"], bank["historical"])


def _molecular(eligible, ids, triplet, scale="logit"):
    valid = ids >= 0
    if (valid.sum(1) < 16).any() or not np.isin(ids[valid], eligible).all():
        raise ValueError("at least 16 eligible personal nominees required")
    j = np.sort(ids, axis=1)
    if ((j[:, :-1] == j[:, 1:]) & (j[:, :-1] >= 0)).any():
        raise ValueError("duplicate personal nominee")
    loc = np.searchsorted(eligible, ids)
    loc[~valid] = S
    a, b, c = np.moveaxis(triplet, 2, 0)
    if scale == "logit":
        direct, tested, signed = expit(a), expit(b), expit(c)
    elif scale == "relative":
        # In the retrospective W scorer only the conditional head is a logit.
        # The other two are log probabilities normalized over receptors.
        if max(a[valid].max(), b[valid].max()) > 1.e-5:
            raise ValueError("relative head requires log probabilities")
        direct, tested, signed = np.exp(a), np.exp(b), expit(c)
    elif scale == "probability":
        if (triplet[valid] < 0).any() or (triplet[valid] > 1).any():
            raise ValueError("probability outside [0,1]")
        direct, tested, signed = a, b, c
    else:
        raise ValueError("unknown input scale")
    positive = .5 * (direct + tested * signed)
    sequence = np.argsort(-np.where(valid, positive, -1.), axis=1, kind="stable")
    stable = np.argsort(sequence, axis=1, kind="stable")
    rank = 1. / (1. + stable.astype("f"))
    values = dict(active=positive, report=tested, conditional=signed, contact=tested*signed,
                  primary=stable == 0, admitted=stable < 10, rank=rank*(stable < 10), candidate=valid)
    return NS(target=loc, sequence=sequence, values=values, eligible=eligible)


def estimate(routes, *, eligible, ids, triplet, proposal, prior, models, feature_names,
             scale="logit", threads=2):
    """Return a 28-target panel and four posterior forecasts per submitted row.

    triplet holds direct active, measured, and conditional active values,
    in that order, on the supplied 72-target panel. Fill invalid target
    positions with -1. The independent molecular graph proposal gives 32
    distinct IDs in its own rank order. Priors have 41 columns per receptor.
    Supply an authenticated model and feature schema for the intended role.
    """
    n = routes.n
    ids, eligible, proposal = map(np.asarray, (ids, eligible, proposal))
    triplet, prior = np.asarray(triplet, "f"), np.asarray(prior, "f2")
    if (eligible.shape != (S,) or eligible.dtype.kind not in "iu" or (eligible < 0).any()
            or not (eligible[1:] > eligible[:-1]).all()):
        raise ValueError("invalid target axis")
    if (ids.shape != (n, 72) or ids.dtype.kind not in "iu" or (ids < -1).any()
            or triplet.shape != (n, 72, 3) or not np.isfinite(triplet[ids >= 0]).all()):
        raise ValueError("invalid personal forecast dimensions")
    if (proposal.shape != (n, 32) or proposal.dtype.kind not in "iu"
            or not np.isin(proposal, eligible).all() or (np.diff(np.sort(proposal, 1), axis=1) == 0).any()):
        raise ValueError("invalid independent graph proposal")
    if prior.shape != (S, 41) or not np.isfinite(prior).all():
        raise ValueError("invalid prior")
    triplet = np.where((ids >= 0)[:, :, None], triplet, 0.)
    d = _molecular(eligible, ids, triplet, scale=scale)
    panel, features, names, _ = _project(routes, d, np.searchsorted(eligible, proposal))
    if names != list(feature_names):
        raise ValueError("feature alignment mismatch")
    blocks = np.concatenate([features, prior[panel]], axis=2)
    x = blocks.reshape(n * 28, -1).astype("f")
    answers = {}
    for label in HEADS:
        model = models[label]
        if model.num_feature() != x.shape[1]:
            raise ValueError("unexpected posterior width")
        y = model.predict(x, num_threads=threads).reshape(n, 28).astype("f")
        if not np.isfinite(y).all() or (y < 0).any() or (y > 1).any():
            raise RuntimeError("invalid posterior forecast")
        answers[label] = y
    return dict(panel=eligible[panel], **answers)
