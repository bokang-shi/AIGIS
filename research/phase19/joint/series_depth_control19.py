"""Conditional voter draws at the *same* receiving pair, after initial correction."""
import numpy as np
from series_depth19 import apply
D=20429
def tally(x,t):
    n=len(x.start);a=t.a;b=t.b;m=len(a)
    group=np.unique(x.alias,return_inverse=True)[1].ravel()
    width=int(group.max())+1
    def encode(o):
        first=o[:,a].astype('i8');second=o[:,b].astype('i8')
        code=D*np.minimum(first,second)+np.maximum(first,second)
        return code,(first<second)
    source,yes=encode(x.original)
    need,wants=encode(x.start)
    rows,cols=np.nonzero(x.use[:,a]&x.use[:,b])
    if not len(rows):return np.zeros((n,m),'i4'),np.zeros((n,m),'i4')
    # Resolve conflicting aliases per pair without choosing a privileged copy.
    pair=source[rows,cols];choice=yes[rows,cols]
    code=pair*width+group[rows]
    loc=np.argsort(code,kind='stable')
    run=np.r_[0,np.flatnonzero(np.diff(code[loc]))+1]
    unanimous=np.minimum.reduceat(choice[loc],run)==np.maximum.reduceat(choice[loc],run)
    rep=loc[run[unanimous]]
    if not len(rep):return np.zeros((n,m),'i4'),np.zeros((n,m),'i4')
    unique=code[rep]
    against=choice[rep];registered=pair[rep]
    occupied,start,count=np.unique(registered,return_index=True,return_counts=True)
    yes_count=np.add.reduceat(against.astype('i4'),start)
    k=np.searchsorted(occupied,need).clip(0,len(occupied)-1)
    legal=occupied[k]==need
    query=need*width+group[:,None]
    j=np.searchsorted(unique,query).clip(0,len(unique)-1)
    contributes=unique[j]==query
    total=np.where(legal,count[k],0)-contributes
    for_low=np.where(legal,yes_count[k],0)-(contributes&against[j])
    votes=np.where(wants,total-for_low,for_low)
    assert np.all((votes>=t.win)&(total>=t.count)&(total-votes>=t.count-t.win))
    return total.astype('i4'),votes.astype('i4')

def simulate(x,t,replicates):
    total,vote=tally(x,t)
    other=total-t.count;lose=vote-t.win
    limit=np.minimum(other,t.count)
    draw5={};mask=t.eligible&(t.b>=2)
    for i in range(replicates):
        rng=np.random.default_rng(85181273+i)
        for kind,n,v,draw in (('mixed',total,vote,t.count),('near',t.count,t.win,limit),('far',other,lose,limit)):
            win=np.zeros_like(draw);need=draw>=3
            win[need]=rng.hypergeometric(v[need],n[need]-v[need],draw[need])
            draw5[kind+str(i)]=apply(x,t,'votes',count=draw,win=win)
    stats=dict(eligible=int(mask.sum()),near=int(np.sum(mask&(t.count>=3))),matched=int(np.sum(mask&(limit>=3))),
           near_rows=int(np.sum((mask&(t.count>=3)).any(1))),
           matched_rows=int(np.sum((mask&(limit>=3)).any(1))),replicates=replicates)
    return draw5,stats
