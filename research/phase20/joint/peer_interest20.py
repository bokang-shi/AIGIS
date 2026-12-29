"""Two disjoint sender searches and supervised-compatible pair descriptors."""
from types import SimpleNamespace as Box
import numpy as np
import conditional_control20 as probabilities

PLAN='PEER_INTEREST.md'
K=24
CUT=12
PRIMARY=('assigned','reports','response_assigned')
BIOLOGICAL=('protein','consensus')
PLACEBO=('scrambled','relocated')
SOURCES=(*PRIMARY,*BIOLOGICAL,*PLACEBO)
CHEMICAL=('fp0','fp1','fp2','fp3','fp4','maximum','minimum','weighted','alternate',
          'size0','size1','size2','size3','size4','sender_mass','receiver_mass')
EVIDENCE=('own_peak','other_peak','own_coverage','other_coverage','matching_first',
          'common3','common12','winner_here','winner_there','other_on_own','own_on_other',
          'common_mass','own_capture','other_capture','common_rank','mass_ratio')
FEATURES=(*CHEMICAL,*(name+'_'+key for name in SOURCES for key in EVIDENCE))
WIDTH=len(FEATURES)
ROLL=16384
POPCOUNT=probabilities.links.COUNTS


def candidates(direct,graph,*,batch=160):
    """Stable Bhattacharyya similarity on molecular profiles, excluding prior senders."""
    n=len(direct)
    identified=graph.g
    reference=identified.reference
    chem=identified.edge
    assert chem.shape==(n,K) and direct.shape==(n,2117)
    if not np.isfinite(direct).all()or (direct<0).any():
        raise ValueError('Bad profile')
    owner=identified.omit
    count=len(reference)
    picks=np.full_like(chem,-1)
    if count>K+1:
        reverse=np.full(n,-1,'i4')
        reverse[reference]=np.arange(count)
        if (reverse[chem[chem>=0]]<0).any():
            raise ValueError('Invalid chemistry representatives')
        # Quantisation fixes even exact close ties across BLAS block orders.
        embedded=np.rint(np.sqrt(direct.astype('f8'))*32767.)
        matrix=np.ascontiguousarray(embedded[reference].T)
        for lo in range(0,n,batch):
            idx=np.arange(lo,min(lo+batch,n))
            score=embedded[idx]@matrix
            prohibited=owner[idx,None]==owner[reference]
            row,col=np.nonzero(chem[idx]>=0)
            prohibited[row,reverse[chem[idx][row,col]]]=True
            score[prohibited]=-1.
            top=np.argsort(-score,axis=1,kind='stable')[:,:K]
            picks[idx]=np.where(np.take_along_axis(score,top,axis=1)>=0,reference[top],-1)
    joined=np.column_stack((chem,picks))
    q,j=np.nonzero(joined>=0)
    a=joined[q,j]
    owners=np.sort(np.where(joined>=0,owner[joined.clip(min=0)],-1),axis=1)
    if ((np.diff(owners,axis=1)==0)&(owners[:,1:]>=0)).any()or (owner[q]==owner[a]).any():
        raise ValueError('Repeated speaker or self reference')
    assert np.isin(a,reference).all() and np.all((joined>=0).sum(1)==min(count-1,2*K))
    return q.astype('i4'),a.astype('i4'),j.astype('i2')


def chemistry(fp,q,a):
    mass=POPCOUNT[fp].sum(2,dtype='i4')
    result=np.empty((len(q),len(CHEMICAL)),'f2')
    first,second=probabilities.links.search.PRIMARY,probabilities.links.search.SECONDARY
    for lo in range(0,len(a),4096):
        part=slice(lo,lo+4096)
        p,t=q[part],a[part]
        common=POPCOUNT[fp[p]&fp[t]].sum(2,dtype='i4')
        sim=(common/np.maximum(1,mass[p]+mass[t]-common)).astype('f')
        relative=np.log((1.+mass[t])/(1.+mass[p]))
        result[part]=np.column_stack((sim,sim.max(1),sim.min(1),(sim*first).sum(1),
            (sim*second).sum(1),relative,np.log1p(mass[t].sum(1)),np.log1p(mass[p].sum(1))))
    return result


def compare(x,top,q,a):
    """Both directions matter. No receptor address appears in a feature."""
    result=np.empty((len(q),len(EVIDENCE)),'f2')
    peak=np.take_along_axis(x,top,1)
    reciprocal=1./np.arange(1,CUT+1)
    for lo in range(0,len(q),ROLL):
        s=slice(lo,lo+ROLL)
        p,t=q[s],a[s]
        i,j=top[p],top[t]
        u,v=peak[p],peak[t]
        agree=i[:,:,None]==j[:,None,:]
        overlap=agree.sum((1,2))
        right=x[t[:,None],i]
        left=x[p[:,None],j]
        weighted=(agree*reciprocal[:,None]*reciprocal[None,:]).sum((1,2))
        mass=np.sqrt(u*right).sum(1)+np.sqrt(v*left).sum(1)
        result[s]=np.column_stack((u[:,0],v[:,0],u.sum(1),v.sum(1),agree[:,0,0],
            agree[:,:3,:3].sum((1,2)),overlap,agree[:,0,:].any(1),agree[:,:,0].any(1),
            np.log(right[:,0]+1.e-9),np.log(left[:,0]+1.e-9),mass,
            right.sum(1),left.sum(1),weighted,np.log((v[:,0]+1.e-9)/(u[:,0]+1.e-9))))
    return result


def features(fp,direct,graph):
    q,a,j=candidates(direct['assigned'],graph)
    x=np.empty((len(q),WIDTH),'f2')
    ptr=len(CHEMICAL)
    x[:,:ptr]=chemistry(fp,q,a)
    for key in SOURCES:
        stop=ptr+len(EVIDENCE)
        top=probabilities.propose(direct[key],CUT)
        x[:,ptr:stop]=compare(direct[key],top,q,a)
        ptr=stop
    assert ptr==WIDTH and np.isfinite(x).all()
    if len(q):
        w=j<K
        np.testing.assert_array_equal(x[w,:5],graph.g.sim[q[w],j[w]])
    return Box(left=q,right=a,rank=j,traits=x)


def columns(mode):
    if mode=='chemical':
        return tuple(range(len(CHEMICAL)))
    use=PLACEBO if mode=='reassigned'else BIOLOGICAL
    sources=PRIMARY if mode=='carrier' else (*PRIMARY,*use)
    ptr=len(CHEMICAL)
    return (*tuple(range(ptr)),*(ptr+len(EVIDENCE)*SOURCES.index(item)+offset
              for item in sources for offset in range(len(EVIDENCE))))
