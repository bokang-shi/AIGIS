"""ID-agnostic voting features. Received inputs are ranks and chemistry only.

A negative ID denotes no nomination. It never denotes a measured response.
All functions use supplied sender lists directly, never other inferred lists.
"""
from types import SimpleNamespace as Box
import numpy as np
from context_kernel20 import PRIMARY, SECONDARY, K

TEN = 10
LIMIT = TEN + 16
WIDTH = 2*K
RANK = np.arange(1,TEN+1,dtype='f8')
DISCOUNT = .24 + .76 / RANK**.75
ACTIVE = np.r_[0.,DISCOUNT]


def rank_input(order):
    n=len(order)
    if not n or order.shape!=(n,TEN) or order.dtype.kind!='i' or order.min() < -1 or order.max()>32766:
        raise ValueError('Require a signed n by ten ranked list of IDs or -1')
    if (order[:,0]<0).any() or np.any((order[:,:-1]<0)&(order[:,1:]>=0)):
        raise ValueError('Expected at least one nomination followed only by padding')
    s=np.sort(order,axis=1)
    if np.any((s[:,1:]==s[:,:-1])&(s[:,1:]>=0)):
        raise ValueError('Duplicate target within a rank list')
    return order.astype('i2',copy=False)


def _counts(order,unit,selected):
    """Integer support by stratum, target and role."""
    ix=np.flatnonzero(selected)
    row,col=np.nonzero(order[ix]>=0)
    key=unit[ix[row]].astype('i8')*32768+order[ix[row],col]
    unique,inv,mass=np.unique(key,return_inverse=True,return_counts=True)
    first=np.bincount(inv.ravel(),weights=col==0,minlength=len(mass)).astype('i4')
    size=np.bincount(unit[ix],minlength=int(unit.max())+1)
    return Box(keys=np.r_[unique,-1],value=np.r_[mass,0].astype('i4'),leader=np.r_[first,0].astype('i4'),
               size=size,unit=unit)


def _match(book,r,ids):
    unit=book.unit[r]
    key=unit[:,None].astype('i8')*32768+ids
    # The sentinel is isolated from the monotone lookup.
    at=np.searchsorted(book.keys[:-1],key)
    at=np.where((book.keys[at]==key)&(ids>=0),at,-1)
    return book.size[unit],book.value[at],book.leader[at]


def frequency(order,graph):
    n=len(order)
    selected=np.zeros(n,bool)
    selected[graph.reference]=True
    _,unit=np.unique(graph.unit,return_inverse=True)
    unit=unit.ravel()
    _,group=np.unique(np.column_stack((unit,graph.omit)),axis=0,return_inverse=True)
    a=_counts(order,unit,selected)
    b=_counts(order,group.ravel(),selected)

    def query(r,ids):
        count,cast,top=_match(a,r,ids)
        omit,self_cast,self_top=_match(b,r,ids)
        left=count-omit
        cast-=self_cast
        top-=self_top
        assert np.all((cast>=top)&(top>=0)&(cast<=left[:,None]))
        return left,cast,top
    return query


def validate(order,g):
    n=len(order)
    if g.edge.shape!=(n,WIDTH) or g.sim.shape!=(n,WIDTH,5) or g.edge.dtype.kind!='i':
        raise ValueError('Peer geometry dimensions')
    for x in (g.omit,g.unit):
        if x.shape!=(n,) or x.dtype.kind not in 'ui':
            raise ValueError('Assignment dimensions')
    ref=g.reference
    if (ref.ndim!=1 or ref.dtype.kind not in 'ui' or len(np.unique(ref))!=len(ref)
            or (len(ref) and (ref.min()<0 or ref.max()>=n))):
        raise ValueError('Reference indices')
    if g.edge.min() < -1 or g.edge.max()>=n or g.sim.min()<0 or g.sim.max()>1 or not np.isfinite(g.sim).all():
        raise ValueError('Peer index or chemical similarity')
    ok=g.edge>=0
    i,j=np.nonzero(ok)
    p=g.edge[i,j]
    if not np.isin(p,ref).all() or (g.unit[i]!=g.unit[p]).any() or (g.omit[i]==g.omit[p]).any():
        raise ValueError('Forbidden sender')
    e=np.sort(g.edge,axis=1)
    if ((e[:,1:]==e[:,:-1])&(e[:,1:]>=0)).any() or (g.sim[~ok]!=0).any():
        raise ValueError('Duplicate owner or nonzero missing edge')
    if np.any((~ok[:,:-1])&ok[:,1:]):
        raise ValueError('Nonconsecutive peers')


def _ballot(own,speakers,weight):
    n=len(own)
    # Sort local identities, not an entire proteome. Integer IDs are transient
    # lookup keys. No such identifier enters the learned predictor.
    locations=np.concatenate((own,speakers.reshape(n,-1)),axis=1)
    keys=np.sort(locations,axis=1)

    present=keys>=0
    present[:,1:] &= keys[:,1:]!=keys[:,:-1]
    dense=np.where(present,keys,-1)
    r=np.arange(n)
    axis=(r*32768).astype('i8')
    lookup=keys+axis[:,None]
    # -1 padding of the next row exceeds every valid ID in this row.
    slot=np.searchsorted(lookup.ravel(),locations+axis[:,None]).reshape(locations.shape)

    slot-=r[:,None]*keys.shape[1]
    address=slot[:,TEN:].reshape(speakers.shape)
    votes=np.zeros_like(keys,dtype='f8')
    scaled=weight[:,:,None]*DISCOUNT
    ii,jj,kk=np.nonzero(speakers>=0)
    np.add.at(votes,(ii,address[ii,jj,kk]),scaled[ii,jj,kk])
    i,j=np.nonzero(own>=0)
    votes[i,slot[i,j]]=-np.inf
    nominees=np.argsort(-np.where((votes>0)&present,votes,-np.inf),axis=1,kind='stable')[:,:LIMIT-TEN]
    suggested=np.where(votes[r[:,None],nominees]>0,dense[r[:,None],nominees],-1)
    offer=np.column_stack((own,suggested))
    ix=np.column_stack((slot[:,:TEN],nominees))
    legal=offer>=0
    lookup_offer=np.full_like(keys,-1,dtype='i2')
    i,j=np.nonzero(legal)
    lookup_offer[i,ix[i,j]]=j
    target=lookup_offer[ii,address[ii,jj,kk]]
    keep=target>=0
    rank=np.zeros((n,LIMIT,WIDTH),'u1')
    rank[ii[keep],target[keep],jj[keep]]=kk[keep]+1
    return offer,rank


def block(r,molecular,graph,freq):
    """Return opportunities, semantic field names and row × candidate × field."""
    n=len(r)
    edge=graph.edge[r]
    ok=edge>=0
    own=molecular[r]
    speakers=np.where(ok[:,:,None],molecular[edge.clip(min=0)],-1)
    similar=graph.sim[r].astype('f8')
    # Elementwise sums keep CPU batch length from affecting tied decisions.
    blend=np.sum(similar*PRIMARY,axis=2)
    other=np.sum(similar*SECONDARY,axis=2)
    weight=(.1+.9*blend)**2*ok
    offers,rank=_ballot(own,speakers,weight)
    prior=np.broadcast_to(np.r_[RANK,np.zeros(LIMIT-TEN)],offers.shape)
    legal=offers>=0
    place=rank>0
    leader=rank==1
    merit=ACTIVE[rank]
    active=ok.sum(1)
    reference,casts,first=freq(r,offers)
    # Give each side's held-out target no credit for its own overlap.
    overlap=place[:,:TEN].sum(1)
    common=overlap[:,None,:]-place*(prior>0)[:,:,None]
    assert common.min()>=0 and np.all(active<=reference)
    channels={}
    def store(name,value):
        channels[name]=np.broadcast_to(value,offers.shape)
    def single(name,value):
        store(name,np.asarray(value)[:,None])
    def ratio(num,den):
        return num / np.maximum(den,1.e-7)
    store('prior',prior)
    store('strength',ACTIVE[prior.astype('i4')])
    store('introduced',prior==0)
    single('prior_length',(own>=0).sum(1))
    single('supply_log',np.log1p(reference))
    single('contact_count',active)
    single('best_blend',blend.max(1))
    single('best_other',other.max(1))
    single('density',ratio(blend.sum(1),active))
    single('close_peers',(blend>=.45).sum(1))
    single('similarity_gap',blend[:,0]-blend[:,1])
    single('common_max',overlap.max(1))
    single('common_mean',ratio(overlap.sum(1),active))
    store('supply_count',np.log1p(casts))
    store('supply_rate',ratio(casts,reference[:,None]))
    store('supply_first',ratio(first,reference[:,None]))
    store('supply_preference',ratio(first,casts))
    count=place.sum(2)
    top=leader.sum(2)
    store('count',count)
    store('leader_count',top)
    store('reach',ratio(count,active[:,None]))
    store('ranked_first',ratio(top,count))
    store('best_rank',merit.max(2))
    store('rank_mean',ratio(rank.sum(2),count))
    store('nearest_rank',merit[:,:,0])
    store('second_rank',merit[:,:,1])
    store('nearest',np.max(place*blend[:,None,:],2))
    store('nearest_secondary',np.max(place*other[:,None,:],2))
    store('mean_chemistry',ratio(np.sum(place*blend[:,None,:],2),count))
    store('nearest_deficit',np.max(blend,1)[:,None]-np.max(place*blend[:,None,:],2))
    for i in range(5):
        store('voter_peak_'+str(i),np.max(place*similar[:,None,:,i],2))
    store('agreement_peak',np.max(place*common,2))
    store('agreement_mean',ratio(np.sum(place*common,2),count))
    for label,source in (('primary',slice(0,K)),('secondary',slice(K,WIDTH)),('first3',slice(0,3))):
        selected=ok[:,source]
        scale=selected.sum(1)[:,None]
        store(label+'_rate',ratio(place[:,:,source].sum(2),scale))
        store(label+'_first',ratio(leader[:,:,source].sum(2),scale))
        store(label+'_rr',ratio(merit[:,:,source].sum(2),scale))
    peers=weight[:,None,:]
    agreement=peers*(.25+common*.10)
    # Include the observed preference over the query leader when both are
    # proposed. Missing speakers never supply an active-versus-weak contrast.
    for key,w in (('chem',peers),('common',agreement)):
        total=w.sum(2)
        local=place*w
        value=merit*w
        votes=value.sum(2)
        norm=ratio(votes,total)
        lead=merit[:,0:1]
        paired=place&place[:,0:1]
        compare=w*paired
        store(key+'_support',ratio(local.sum(2),total))
        store(key+'_value',norm)
        store(key+'_lead',ratio((leader*w).sum(2),total))
        store(key+'_from_best',norm-norm.max(1)[:,None])
        store(key+'_from_first',norm-norm[:,:1])
        store(key+'_delete1',ratio(votes-value.max(2),total))
        store(key+'_effective',ratio(local.sum(2)**2,(local**2).sum(2)))
        store(key+'_wins',ratio(((merit>lead)*compare).sum(2),compare.sum(2)))
        store(key+'_both',ratio(compare.sum(2),total))
        store(key+'_new',ratio((local*(lead==0)).sum(2),total))
        store(key+'_exclusive',ratio((local*(overlap[:,None]==1)).sum(2),total))
    store('focus',np.log((count+.5)/(active[:,None]+1))-np.log((casts+.5)/(reference[:,None]+1)))
    z=np.empty((*offers.shape,len(channels)),dtype='f2')
    for j,value in enumerate(channels.values()):
        z[:,:,j]=value
    z[~legal]=0
    assert np.isfinite(z).all()
    return Box(ids=offers,x=z,names=list(channels))


def extract(molecular,graph,*,step=512):
    x=rank_input(molecular)
    validate(x,graph)
    query=frequency(x,graph)
    for start in range(0,len(x),step):
        r=np.arange(start,min(start+step,len(x)))
        yield r,block(r,x,graph,query)
