"""Paired readout for a committed synthetic protein holdout. No estimator fitting."""
from types import SimpleNamespace as NS
import numpy as np
import admit20 as c
import paired_assess20 as bench

def groups(x):
    ident,index,count=np.unique(x,return_inverse=True,return_counts=True)
    return ident,index.ravel(),count
def conditional(key,y,z):
    """Exact AUC, tied scores half, observed signs only. One row per mixed unit."""
    assert np.all(np.isin(y,(-1,1)))and z.shape[0]==len(y)and np.isfinite(z).all()
    uid,ix,n=groups(key)
    # rank within unit by increasing score
    p=np.bincount(ix,weights=y>0,minlength=len(n)).astype('i8')
    count=p*(n-p)
    ok=count>0
    out=np.empty((ok.sum(),z.shape[1]),'d')
    start=n.cumsum()-n
    if not np.any(ok):return NS(group=uid[ok],weights=count[ok],values=out)
    for j in range(z.shape[1]):
        v=z[:,j];order=np.lexsort((v,ix))
        sort=ix[order]
        cuts=np.flatnonzero(np.r_[True,(np.diff(sort)!=0)|(np.diff(v[order])!=0),True])
        # average of inclusive 1-based ranks, then reset rank origin per unit
        ranks=np.repeat((cuts[:-1]+cuts[1:]+1)*.5,np.diff(cuts))-start[sort]
        statistic=np.bincount(sort,weights=ranks*(y[order]>0),minlength=len(n))-p*(p+1)/2
        out[:,j]=statistic[ok]/count[ok]
    if not np.all((out>=0)&(out<=1)):raise ArithmeticError('sign rank')
    return NS(group=uid[ok],weights=count[ok],values=out)
def events(b,s):
    """Registered responses on the exact later eligible set."""
    take=np.zeros(len(b.q),bool);take[s['q']]=True
    key=b.key[:-1]
    q=key//c.T
    t=key%c.T
    # Eligibility applies to the approved later rows. The earlier block has one
    # out-of-axis positive that remains in its own pooled AP denominator.
    assert b.ok[t[take[q]]].all()
    rev=np.full(c.T,-1,'i4');rev[s['target']]=np.arange(c.S)
    subset=take[q]
    i=rev[t[subset]]
    assert (i>=0).all()and b.n[s['q']].sum()==(b.event[:-1][subset]>0).sum()
    return NS(q=q[subset],t=i,y=b.event[:-1][subset],g=b.group[q[subset]])
def uncover(q,t,rows):
    """Position 1..10 in each submitted ranked list, zero means absent."""
    eq=rows[q]==t[:,None]
    if np.max(eq.sum(1),initial=0)>1:raise ValueError('duplicate nominee')
    return (eq@np.arange(1,11,dtype='i2')).astype('i1')
def packet_members(b,ev,s,regime,fold,data,support,kinds):
    target=s['target']
    ids=np.flatnonzero(s[regime]==fold)
    c.eq(data.held,ids);c.eq(data.eligible,target);c.eq(data.q,s['q'])
    c.eq(np.unique(data.donor),data.donor)
    assert not np.intersect1d(ids,data.donor).size
    if regime=='family':
        assert not np.intersect1d(s['component'][ids],s['component'][data.donor]).size
    assert not np.intersect1d(s['sequence'][ids],s['sequence'][data.donor]).size
    assert len(data.q)==c.SIZE and data.forecast.shape==(len(kinds),c.SIZE,len(ids))
    assert data.full.shape==data.restricted.shape==(len(kinds),c.SIZE,10)
    for order in [data.direct,data.full,data.restricted]:
        if not b.ok[order].all()or np.any(np.diff(np.sort(order,axis=-1),axis=-1)==0):
            raise ValueError('invalid top ten')
    assert np.isin(data.direct,target[data.donor]).all()and np.isin(data.restricted,target[ids]).all()
    subset=s[regime][ev.t]==fold
    q,t,y,g=[v[subset]for v in (ev.q,ev.t,ev.y,ev.g)]
    qpos=np.searchsorted(data.q,q);tpos=np.searchsorted(ids,t)
    c.eq(data.q[qpos],q);c.eq(ids[tpos],t)
    observed=dict(q=q,t=t,y=y,g=g,role=np.full(len(y),fold,'i1'),component=s['component'][t],prior=support[t])
    assert len(np.unique(t))>0
    cols=len(kinds)+len(data.test)
    assigned=np.tile(tpos,(cols,1)).astype('i4')
    c.eq(np.sort(data.test,axis=1),np.tile(np.arange(len(ids)),(len(data.test),1)))
    assigned[len(kinds):]=data.test[:,tpos]
    for key in ('full','restricted','score'):
        mat=np.empty((len(q),cols),dtype='f4'if key=='score'else'i1')
        for j,ix in enumerate(assigned):
            head=j if j<len(kinds)else 0
            if key=='score':mat[:,j]=data.forecast[head,qpos,ix]
            else:mat[:,j]=uncover(qpos,target[ids[ix]],getattr(data,key)[head])
        observed[key]=mat
    # All measured opportunities are held only in their corresponding role.
    for j in range(len(kinds)):
        ix=np.linspace(0,len(data.q)-1,31,dtype='i4')
        scores=data.forecast[j,ix]
        actual=target[ids[np.argsort(-scores,axis=1,kind='stable')[:,:10]]]
        c.eq(actual,data.restricted[j,ix])
    return observed
def change(b,data):
    q=data.q.astype('i8')
    base=bench.values(b,q,data.direct)
    result=[]
    for order in data.full:
        x=bench.values(b,q,order)
        added=~(order[:,:,None]==data.direct[:,None,:]).any(2)
        lost=~(data.direct[:,:,None]==order[:,None,:]).any(2)
        result.append(dict(removed=lost.sum(1),gain=(added&x.pos).sum(1),weak_gain=(added&x.neg).sum(1),
            loss=(lost&base.pos).sum(1),weak_loss=(lost&base.neg).sum(1),hits=x.active,weak=x.weak,
            incoming=base.active,incoming_weak=base.weak,ap_base=base.ap,ap=x.ap,first=x.first,
            weak1=x.bad,first_base=base.first,weak1_base=base.bad))
    t={key:np.column_stack([z[key]for z in result])for key in result[0]}
    c.eq(t['incoming']+t['gain']-t['loss'],t['hits'])
    c.eq(t['incoming_weak']+t['weak_gain']-t['weak_loss'],t['weak'])
    return t
def collapse(parts,take=None):
    use=parts if take is None else [parts[j]for j in take]
    if not use:raise ValueError('empty selection')
    return NS(**{key:np.concatenate([d[key]for d in use],axis=0)for key in use[0]})
def averages(row,key,x):
    row[key]=float(np.mean(x))if len(x)else None
def interval(x,g,prefix,count=False):
    mid,lo,hi=bench.ci(x,g,count=count)
    return {prefix:mid,prefix+'_low':lo,prefix+'_high':hi}
def omit(x,g,prefix,count=False):
    _,i,n=groups(g)
    if len(n)<=1:return {prefix:None,prefix+'_maximum':None,prefix+'_positive':int(np.sum(x)>0)}
    delta=np.bincount(i,weights=x)
    om=(np.sum(x)-delta)if count else (np.sum(x)-delta)/(len(x)-n)
    return {prefix:float(om.min()),prefix+'_maximum':float(om.max()),prefix+'_positive':int((delta>0.).sum())}
def grouped_ap(i,npos,rank,pos):
    """AP@10 on held actives with ranks in the submitted competition."""
    assert len(i)==len(pos)==len(rank)
    good=(rank>0)&pos
    grid=np.zeros((len(npos),10),'i1')
    grid[i[good],rank[good]-1]=1
    assert int(grid.sum())==int(good.sum())
    return (grid*np.cumsum(grid,1)/np.arange(1,11)).sum(1)/npos.clip(1)
def weights(a):
    return np.arange(a.shape[1])
def measured_cost(b,changes,q,methods,common):
    rows=[]
    for j,arm in enumerate(methods):
        h=dict(**common,arm=arm,queries=len(q),positive=int((b.n[q]>0).sum()))
        for name,v in vars(changes).items():
            if name not in ('ap','ap_base'):h[name]=int(v[:,j].sum())
        use=b.n[q]>0
        h['ap']=float(changes.ap[use,j].mean());h['ap_base']=float(changes.ap_base[use,j].mean())
        h.update(interval((changes.ap-changes.ap_base)[use,j],b.group[q[use]],'delta'))
        h.update(interval(changes.gain[:,j]-changes.loss[:,j],b.group[q],'active_delta',True))
        h.update(interval(changes.weak_gain[:,j]-changes.weak_loss[:,j],b.group[q],'weak_delta',True))
        rows.append(h)
    return rows


def recovery(data,methods,kinds,common):
    pos=data.y>0
    rows=[];contrasts=[]
    query=data.q.astype('i8')*100+data.role
    unit,ix,n=groups(query)
    npos=np.bincount(ix,weights=pos,minlength=len(unit)).astype('i8')
    use=npos>0
    iq,first=np.unique(query,return_index=True);c.eq(iq,unit)
    group=data.g[first];c.eq(group[ix],data.g)
    base=dict(**common,observed=len(pos),active=int(pos.sum()),weak=int((~pos).sum()),
          queries=len(np.unique(data.q)),units=len(unit),positive_roles=int(use.sum()),
          groups=len(np.unique(group)),tested=len(np.unique(data.t)),positive_t=len(np.unique(data.t[pos])),
          active_groups=len(np.unique(data.g[pos])),active_families=len(np.unique(data.component[pos])))
    for address in ('full','restricted'):
        placed=getattr(data,address)
        hit=placed>0
        ap=np.column_stack([grouped_ap(ix,npos,placed[:,k],pos) for k in weights(placed)])
        for j,name in enumerate(methods):
            found=pos&hit[:,j]
            weak=~pos&hit[:,j]
            h=dict(**base,scope=address,arm=name,held_active=int(found.sum()),held_weak=int(weak.sum()),
                active1=int(((placed[:,j]==1)&pos).sum()),weak1=int(((placed[:,j]==1)&~pos).sum()),
                first_queries=len(np.unique(data.q[found])),first_groups=len(np.unique(data.g[found])),
                targets=len(np.unique(data.t[found])),families=len(np.unique(data.component[found])),
                sign_fraction=float(found.sum()/(found.sum()+weak.sum()))if np.any(found|weak)else None)
            averages(h,'held_ap',ap[use,j])
            averages(h,'recall_event',hit[pos,j])
            averages(h,'weak_rate',hit[~pos,j])
            rows.append(h)
        for j in range(1,len(kinds)+1):
            if j<len(kinds):
                ref=kinds[j];base_hit=hit[:,j];base_ap=ap[:,j]
            else:
                ref='recipient_avg';base_hit=hit[:,j:].mean(1);base_ap=ap[:,j:].mean(1)
            delta=hit[:,0].astype('d')-base_hit
            inc=ap[:,0]-base_ap
            h=dict(**base,scope=address,arm=kinds[0],control=ref)
            h.update(interval(inc[use],group[use],'ap'))
            h.update(omit(inc[use],group[use],'ap_drop_group'))
            for tag,m in [('a',pos),('w',~pos)]:
                h.update(interval(delta[m],data.g[m],tag+'_group',True))
                h.update(interval(delta[m],data.component[m],tag+'_family',True))
                h.update(omit(delta[m],data.g[m],tag+'_drop_group',True))
                h.update(omit(delta[m],data.component[m],tag+'_drop_family',True))
                h.update(omit(delta[m],data.t[m],tag+'_drop_target',True))
            contrasts.append(h)
    return rows,contrasts
def paired_sign(data,methods,kinds,common):
    rows=[];comparisons=[]
    for tag,key in [('molecule',data.q.astype('i8')*100+data.role),
                       ('receptor',data.t),('receptor_group',data.g.astype('i8')*c.S+data.t)]:
        result=conditional(key,data.y,data.score)
        uid,src=np.unique(key,return_index=True)
        units=src[np.searchsorted(uid,result.group)]
        by=data.g[units]if tag=='molecule'else data.component[units]
        base=dict(**common,panel=tag,units=len(units),comparisons=int(result.weights.sum()),
           blocks=len(np.unique(by)),axis='group'if tag=='molecule'else'family')
        for j,arm in enumerate(methods):
            v=result.values[:,j]
            value=float(np.average(v,weights=result.weights))if len(v)else None
            h=dict(**base,arm=arm,pair_weighted=value)
            h.update(interval(v,by,'macro'))
            rows.append(h)
        for j in range(1,len(kinds)+1):
            control=kinds[j]if j<len(kinds)else'recipient_avg'
            ref=result.values[:,j]if j<len(kinds)else result.values[:,j:].mean(1)
            v=result.values[:,0]-ref
            h=dict(**base,arm=kinds[0],control=control)
            h.update(interval(v,by,'delta'))
            h.update(omit(v,by,'drop_block'))
            comparisons.append(h)
    return rows,comparisons
def fixture():
    group=np.array([4,0,4,4,4,0,1,1,5,5,6])
    y=np.array([1,1,1,-1,-1,-1,1,-1,-1,-1,1])
    z=np.array([5,3,4,5,3,3,1,2,3,3,3])
    got=conditional(group,y,np.column_stack([z,-z,z*0]))
    c.eq(got.group,[0,1,4]);c.eq(got.weights,[1,1,4])
    c.eq(got.values,[[.5,.5,.5],[0,1,.5],[.625,.375,.5]])
    if len(conditional(group[y==1],y[y==1],z[y==1,None]).values):raise ValueError('false measured comparison')
    ap=grouped_ap(np.array([0,0,0,1]),np.array([3,1]),np.array([1,0,2,7]),np.ones(4,bool))
    np.testing.assert_allclose(ap,[2/3,1/7])
    c.eq(uncover(np.arange(3),np.array([1,3,4]),np.array([[0,1],[1,3],[4,3]])[:,[0,1,0,0,0,0,0,0,0,0]]+np.array([0,0]+[10]*8)),[2,2,1])
if __name__=='__main__':fixture()

