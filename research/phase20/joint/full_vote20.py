"""Label-free inference on full recipient axes. Inputs are caller-provided predictions, never assay outcomes."""
from types import SimpleNamespace as Box

import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix

import ballot_fields20 as fields
import ballot_live20 as live

HEADS=('biology','matched','reassigned','sequence','annotation','panel','union','null_union',
       'direct','rotation','coverage','report','sign','joined')
OPTIONS=('alone','fixed','chemistry','message','strong','multiple','focus')
MOVES=('admit','permitted','weak','strict','extreme','price','last','lead','agree','body')
TOP=20


def probability_codes(x):
    """Stable receiver ranks with compact-ID ties."""
    if x.ndim!=2 or not len(x) or x.shape[1]<TOP or x.shape[1]>32767 or not np.isfinite(x).all():
        raise ValueError('Full finite rank scores required')
    order=np.empty((len(x),TOP),'i2')
    for lo in range(0,len(x),192):
        rows=slice(lo,lo+192)
        order[rows]=np.argsort(-x[rows],axis=1,kind='stable')[:,:TOP]
    return order


def overlap(rank,edge):
    """Number shared in ten and rank agreement on either leader."""
    common=np.empty_like(edge,dtype='f')
    bearing=np.empty_like(edge,dtype='f')
    for lo in range(0,len(rank),384):
        s=slice(lo,lo+384)
        r=rank[s,:10]
        e=edge[s]
        equal=(r[:,None,:,None]==rank[e.clip(min=0),:10][:,:,None,:]) & (e>=0)[:,:,None,None]
        common[s]=equal.sum((2,3))
        bearing[s]=.5*(equal[:,:,0,:].any(2).astype('f')+equal[:,:,:,0].any(2))
    return common,bearing


def geometry(g,order):
    fields.validate(order[:,:10],g)
    linked=g.edge>=0
    current=(g.sim.astype('f8')*fields.PRIMARY).sum(2)
    score,leaders=overlap(order,g.edge)
    count=linked.sum(1)
    peak=current.max(1)
    def normalize(x):
        y=np.where(linked,x,0.)
        return y/y.sum(1,keepdims=True).clip(min=1.e-12)
    chem=normalize((.1+.9*current)**4)
    credibility=.08+.67*np.sqrt(.1*score)+.25*leaders
    weight=normalize(credibility*chem)
    reach=(chem*credibility).sum(1)
    trust=np.clip(.90*(peak-.24)/.46,0.,.90)*(.45+.55*reach)
    return Box(fixed=normalize(np.ones_like(current)),chemical=chem,weight=weight,trust=trust,
               confidence=reach,agreement=score,counts=count,peak=peak,active=count>0)


def operator(g,weight):
    """Keep the original canonical peer order during floating-point accumulation."""
    active=g.edge>=0
    offsets=np.r_[0,active.sum(1).cumsum()].astype('i4')
    if not np.all(np.isfinite(weight)) or np.any(weight<0) or weight.shape!=g.edge.shape:
        raise ValueError('Peer weights')
    return csr_matrix((weight[active].astype('f8'),g.edge[active].astype('i4'),offsets),
                      shape=(len(active),len(active)),copy=True)


def message(votes,g,rank,d,mode='message',*,alternate=None):
    if mode=='alone':
        return votes
    if mode not in OPTIONS:
        raise ValueError(mode)
    n,width=votes.shape
    chosen=g if alternate is None else alternate
    if alternate is not None:
        fields.validate(rank[:,:10],chosen)
        np.testing.assert_array_equal(g.edge>=0,chosen.edge>=0)
    weight=d.fixed if mode=='fixed' else d.chemical if mode=='chemistry' else d.weight
    trust=np.where(d.active,.65,0.) if mode in ('fixed','chemistry') else d.trust
    if mode=='strong':
        trust=np.where(d.active,.85,0.)
    a=operator(chosen,weight)
    own=expit(votes.astype('f8'))
    source=a@own
    if mode=='multiple':
        # A two-step vote includes possible indirect returns. Remove exact own-owner
        # feedback through a two-hop cycle as well as the direct exclusion.
        cycle=(a@a).tocsr(copy=True)
        i=np.repeat(np.arange(n),np.diff(cycle.indptr))
        ok=(chosen.omit[i]!=chosen.omit[cycle.indices])
        cycle.data[~ok]=0.
        cycle.eliminate_zeros()
        mass=np.asarray(cycle.sum(1)).ravel()
        propagated=cycle@own
        propagated+=np.maximum(0.,1.-mass)[:,None]*source
        source=.58*source+.42*propagated
    elif mode=='focus':
        # Correct for extreme overrepresentation from senders in a small
        # number of positions across this particular supply.
        interest=np.zeros(len(own),'f8')
        interest[g.reference]=1.
        day=np.bincount(g.unit,weights=interest)
        identity=np.unique(np.column_stack((g.unit,g.omit)),axis=0,return_inverse=True)[1].ravel()
        hidden=np.bincount(identity,weights=interest)
        recipients=(day[g.unit]-hidden[identity]).clip(min=1.)
        for lo in range(0,width,32):
            sl=slice(lo,lo+32)
            votes_now=own[:,sl]*interest[:,None]
            total=np.zeros((len(day),votes_now.shape[1]),'f8')
            remove=np.zeros((len(hidden),votes_now.shape[1]),'f8')
            np.add.at(total,g.unit,votes_now)
            np.add.at(remove,identity,votes_now)
            rate=(total[g.unit]-remove[identity])/recipients[:,None]
            source[:,sl]=np.maximum(0.,source[:,sl]-.50*rate)
    result=own*(1.-trust[:,None])+trust[:,None]*source
    p=np.clip(result,1.e-12,1.-1.e-12)
    answer=(np.log(p)-np.log1p(-p)).astype('f')
    answer[trust==0]=votes[trust==0]
    return answer


def support(g,rank,width):
    """Number of separate eligible speakers placing a target among their twenty."""
    answer=np.zeros((len(rank),width),'u1')
    for lo in range(0,len(rank),512):
        r=slice(lo,lo+512)
        edge=g.edge[r]
        ii,jj=np.nonzero(edge>=0)
        target=rank[edge[ii,jj]]
        np.add.at(answer[r],(ii[:,None],target),1)
    return answer


def move(anchor,score,count,signs,allowed,modes=MOVES,*,fixed=None):
    """One new candidate or one member exchange, without changing protected roles."""
    base=fields.rank_input(anchor)
    if base.min()<0:
        raise ValueError('A complete starting ten is required')
    n,width=score.shape
    if (len(base)!=n or len(allowed)!=n or allowed.dtype!=bool or base.max()>=width
            or signs.shape!=score.shape or count.shape!=score.shape or
            not (np.isfinite(signs).all() and np.isfinite(score).all())):
        raise ValueError('Incompatible chemical dose or assessment mask')
    if not set(modes).issubset(MOVES):
        raise ValueError('Unknown decision rule')
    legal=np.broadcast_to(allowed[:,None],base.shape).copy()
    if fixed is not None:
        if fixed.dtype!=bool or fixed.shape!=base.shape:
            raise ValueError('Lock geometry')
        legal &= ~fixed
    i=np.arange(n)
    r=i[:,None]
    old=score[r,base]
    signed=signs[r,base]
    free=np.ones_like(score,dtype=bool)
    free[r,base]=False
    entries={}
    for name in modes:
        result=base.copy()
        if name in ('lead','agree','body'):
            # Swap an already nominated member into position 1 or position 4.
            pos=3 if name=='body' else 0
            candidates=legal.copy()
            candidates[:,:pos+1]=False
            candidates &= count[r,base]>=2
            if name!='lead':
                candidates &= signed>=signed[:,pos,None]
            dest=np.argmax(np.where(candidates,old,-np.inf),axis=1)
            take=legal[:,pos]&candidates[i,dest]&(old[i,dest]>=old[:,pos]+np.log(4.))
            j=i[take]
            result[j,pos]=base[j,dest[take]]
            result[j,dest[take]]=base[j,pos]
            np.testing.assert_array_equal(np.sort(result,1),np.sort(base,1))
        else:
            length=1 if name=='last' else 4
            incumbent=legal[:,-length:]
            # Prefer to surrender a later slot on an exact score tie.
            dest=9-np.argmin(np.where(incumbent,old[:,-length:],np.inf)[:,::-1],axis=1)
            minimum=0 if name=='permitted' else 3 if name=='strict' else 2
            challenger=free&(count>=minimum)
            if name in ('strict','weak'):
                challenger &= signs>=signed[i,dest,None]
            candidate=np.argmax(np.where(challenger,score,-np.inf),axis=1)
            threshold=16. if name in ('strict','extreme') else 2. if name=='price' else 4.
            take=legal[i,dest]&challenger[i,candidate]&(score[i,candidate]>=old[i,dest]+np.log(threshold))
            result[i[take],dest[take]]=candidate[take]
            np.testing.assert_array_equal(result[:,:6],base[:,:6])
            assert np.all((result!=base).sum(1)<=1)
        np.testing.assert_array_equal(result[~legal],base[~legal])
        fields.rank_input(result)
        entries[name]=result
    return entries


def predict(scores,fp,raw,neutral,clear,*,anchor=None,sign=None,mode='message',
            choices=('admit',),locked=None,search=live.chemistry.numpy_search):
    """One library and one fixed target axis. Signed inputs are log odds from each molecular predictor.

    If supplied, an anchor is a complete n by 10 compact-index rank list. A row with
    no legal peer or an alert keeps its original answer. No field is fetched externally.
    """
    rank=probability_codes(scores)
    g=live.voters(raw,neutral,fp,clear,rank[:,:10],search=search)
    plan=geometry(g,rank)
    value=message(scores,g,rank,plan,mode)
    count=support(g,rank,scores.shape[1])
    standalone=probability_codes(value)[:,:10]
    if anchor is None:
        return Box(order=standalone,clear=g.clear,voters=plan.counts,owners=g.omit)
    if sign is None:
        if {'weak','strict','agree','body'}&set(choices):
            raise ValueError('Require a measured-response estimate')
        sign=np.zeros_like(scores)
    menus=move(anchor,value,count,sign,plan.active,choices,fixed=locked)
    standalone[~g.clear]=anchor[~g.clear]
    return Box(order=standalone,orders=menus,clear=g.clear,voters=plan.counts,owners=g.omit)
