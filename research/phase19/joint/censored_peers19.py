"""Admission-only library votes with abstention for unobserved rank comparisons."""
from types import SimpleNamespace as NS
import numpy as np
from series_depth19 import terms,apply
from series_depth_control19 import tally

def require(x,m):
    if not x:raise ValueError(m)

def chemistry(fp,g,permitted,block=224):
    """Bit set of eligible chemical identities at exact Tanimoto >= 0.40."""
    count=len(permitted)
    code=fp[:,0].copy().view('V256').ravel()
    order=np.lexsort((code,g))
    key=g[order]
    rep=order[np.r_[True,key[1:]!=key[:-1]]]
    require(np.array_equal(g[rep],np.arange(count)),'group index')
    x=np.unpackbits(fp[rep,0],axis=1).astype('f')
    n=x.sum(1)
    out=[0]*count
    all_ones=int.from_bytes(np.packbits(permitted,bitorder='little').tobytes(),'little')
    for i in range(0,count,block):
        sl=slice(i,i+block)
        common=x[sl]@x.T
        total=n[sl,None]+n[None,:]-common
        active=(5*common>=2*total)&(total>0)
        bits=np.packbits(active,axis=1,bitorder='little')
        for j,row in enumerate(bits,i):
            out[j]=int.from_bytes(row.tobytes(),'little')&all_ones&~(1<<j)
    return out,all_ones

def index(roster,eligible,group,counts,axis):
    """Map each target to every and any alias copy speaking for it."""
    rows,columns=np.nonzero(eligible)
    t=roster[rows,columns].astype('i8')
    require(np.all((t>=0)&(t<axis)),'roster')
    n=len(counts)
    cells,weight=np.unique(t*n+group[rows],return_counts=True)
    protein=cells//n;who=cells%n
    total=counts[who]
    require((weight<=total).all(),'duplicate nomination')
    present=[0]*axis;always=[0]*axis
    for p,j,b in zip(protein.tolist(),who.tolist(),(weight==total).tolist()):
        present[p]|=1<<j
        if b:always[p]|=1<<j
    return NS(any=present,all=always)

def extension(x,t,wide,known,safe):
    n=len(x.fp)
    require(wide.shape[0]==n and wide.shape[1]in (18,36),'roster width')
    require(known.ndim==1 and known.dtype==bool and safe.shape==(n,)and safe.dtype==bool,'eligibility')
    require(wide.min()>=-1 and wide.max()<len(known),'nominee outside axis')
    group=np.unique(x.alias,return_inverse=True)[1].ravel()
    counts=np.bincount(group)
    allowed=np.bincount(group,weights=~safe)==0
    require(np.array_equal(safe,allowed[group]),'uncleared alias')
    require(not np.any(x.use[~safe]),'vetoed speaker')
    q=(wide>=0)&known[wide.clip(0)]&safe[:,None]
    selected=(x.original[:,:,None]==wide[:,None,:])&q[:,None,:]
    require(not np.any(x.use&~selected.any(2)),'rank outside eligible roster')
    left=index(x.original,x.use,group,counts,len(known))
    broad=index(wide,q,group,counts,len(known))
    near,universe=chemistry(x.fp,group,allowed)
    a=x.start[:,t.a];b=x.start[:,t.b]
    # For A alone to speak, every eligible copy must list A and no copy
    # can list B. If only some aliases offer B, its availability is unclear.
    def cells():
        for i,g in enumerate(group.tolist()):
            mask=near[g]
            all_except=universe&~(1<<g)
            for l,r in zip(a[i].tolist(),b[i].tolist()):
                only_left=left.all[l]&~left.any[r]
                only_right=left.all[r]&~left.any[l]
                named_a=only_left&broad.all[r]
                named_b=only_right&broad.all[l]
                missed_a=only_left&~broad.any[r]
                missed_b=only_right&~broad.any[l]
                for pool in (mask,all_except):
                    yield (pool&named_a).bit_count()
                    yield (pool&named_b).bit_count()
                    yield (pool&missed_a).bit_count()
                    yield (pool&missed_b).bit_count()
    m=np.fromiter(cells(),dtype='i4',count=a.size*8).reshape(n,len(t.a),2,4)
    require((m[:,:,0]<=m[:,:,1]).all(),'local exceeds global count')
    return m

def alternatives(x,t,wide,known,safe):
    m=extension(x,t,wide,known,safe)
    global_count,global_opposed=tally(x,t)
    def masses(n,y,data):
        left,right,loss,gain=data.transpose(2,0,1)
        covered=n+left+right
        wins=y+right
        # Estimate the fraction with an observed choice. Three prior ties
        # guard against assigning strong evidence to rare unoffered pairs.
        fraction=covered/(covered+loss+gain+3.)
        return NS(n=n,y=y,c=covered,v=wins,l=left,r=right,miss=loss+gain,g=gain,q=fraction)
    local=masses(t.count,t.win,m[:,:,0]);all_=masses(global_count,global_opposed,m[:,:,1])
    def shrink(d,certainty=1.):
        strength=d.q if certainty is None else certainty
        a=d.miss*strength*(d.c>=3)
        w=d.g*strength*(d.c>=3)
        return d.c+a,d.v+w
    def matched(n,source,yes):
        return n,np.minimum(n,np.maximum(0.,n.astype('f8')*yes/source.clip(1)))
    def contrast(d,copies):
        total=d.l+d.r
        value=np.where(total>0,(d.r+1.)/(total+2.),.5)
        cap=np.minimum(total,copies)
        return d.n+cap,d.y+cap*value
    def scoped(kind):
        from series_depth19 import apply
        n,y=kind
        return apply(x,t,'signed_contest',count=n,win=y)
    sparse,light=shrink(local,None)
    gp,gw=shrink(all_,None)
    own=(local.n,local.y);broad=(all_.n,all_.y)
    offer=(local.c,local.v)
    modes=dict(local=own,matched=matched(local.n,*broad),offered=offer,
         reversed=(local.c,local.y+local.l),
         identity_control=matched(local.c,all_.c,all_.v),
         held_count=matched(local.n,*offer),
         soft=(sparse,light),soft_control=matched(sparse,gp,gw),
         ceiling=shrink(local),cautious=contrast(local,3),
         alone=(local.l+local.r,local.r),
         direction=matched(local.c,local.n,local.y+.5*(local.n==0)),
         broader=(all_.c,all_.v))
    # With no observed pair direction the comparison is a tie.
    modes['direction']=(local.c,np.where(local.n>0,modes['direction'][1],local.c*.5))
    result={k:scoped(v)for k,v in modes.items()}
    original=np.sort(x.start)
    for name,v in result.items():
        np.testing.assert_array_equal(np.sort(v),original)
        np.testing.assert_array_equal(v[~x.valid],x.start[~x.valid])
        if name!='broader':
            isolated=~((local.c>=3)&t.eligible).any(1)
            np.testing.assert_array_equal(v[isolated],x.start[isolated])
    detail=dict(legal=(t.eligible&(local.n>=3)).sum(1),
                eligible_pairs=(t.eligible&(local.c>=3)).sum(1),
                new=(t.eligible&(local.n<3)&(local.c>=3)).sum(1),
                censor=(t.eligible&(local.c>=3)&(local.miss>0)).sum(1),
                first=(t.eligible&(local.c>=3)&(t.a==0)).sum(1))
    return result,detail
