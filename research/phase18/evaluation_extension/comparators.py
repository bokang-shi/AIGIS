"""Perturb only the supplied library, never the fitted models, dates or parent orders."""
from simulate import *
from scipy.spatial import cKDTree

def recentre(r):
    # Standardized five-channel bit densities and counts of historically supported
    # offers. No comparison uses evidence labels for the sampled library.
    support=r.known[r.ids]
    counts=support[:,[0,1,2,10,11]].sum(1)
    density=np.log1p(r.bits)
    x=np.column_stack((density,counts,support.sum(1)))
    return (x-x.mean(0))/x.std(0).clip(.01)
def donors(r):
    rows=r.rep;z=recentre(r)[rows]
    alternatives=cKDTree(z).query(z,k=80,workers=1)[1].astype('i4')
    return rows[alternatives]
def placebo(r,orig,k,choices):
    """Assign a distinct chemistry-complexity matched whole donor row to each recipient edge."""
    rng=np.random.default_rng(k)
    out=np.full_like(orig,-1)
    for i in range(orig.shape[1]):
        src=orig[:,i]
        assert (src>=0).all()
        q=choices[r.group[src]]
        ok=(r.component[q]!=r.component[src,None])&(r.component[q]!=r.component[:,None])
        for j in range(i):ok&=q!=out[:,j,None]
        ok&=np.cumsum(ok,axis=1)<=12
        mask=ok.any(1)
        where=np.argmax(rng.random(q.shape)*ok,axis=1)
        out[mask,i]=q[mask,where[mask]]
        if (~mask).any():
            z=recentre(r);x=z[r.rep]
            for b in np.flatnonzero(~mask):
                valid=(r.component[r.rep]!=r.component[b])&(r.component[r.rep]!=r.component[src[b]])
                valid&=~np.isin(r.rep,out[b,:i])
                d=np.where(valid,np.square(x-z[src[b]]).sum(1),np.inf)
                p=np.argpartition(d,11)[:12]
                out[b,i]=r.rep[rng.choice(p)]
    assert (out>=0).all() and (np.diff(np.sort(out,axis=1),axis=1)>0).all()
    assert np.all(r.component[out]!=r.component[:,None]) and np.all(r.component[out]!=r.component[orig])
    return out
def aliases(r):
    # A genuine alternative chosen from each observed alias group. Removing a
    # representative, keeping all queries as focal recipients, changes the donor.
    # Every changed group has exactly one donor. Split aliases are never peers.
    order=np.arange(N)
    alt=np.full(len(r.rep),-1,'i4')
    different=order!=r.rep[r.group]
    np.maximum.at(alt,r.group[different],order[different])
    alt[alt<0]=r.rep[alt<0]
    return alt
def decisions(r,p,e,base_ids=None):
    # Known theorem for this release. If the same target never attracts two
    # peer votes, neither output can be modified. The full replay above did
    # not use this shortcut. Rows still index exactly the supplied fingerprints.
    valid=(p>=0)&(e[:,:,0]>.33)
    cap=r.ids[p.clip(min=0)][:,:,[0,1,2,10,11]]
    x=np.sort(np.where(valid[:,:,None],cap,-1).reshape(N,-1),axis=1)
    repeat=((x[:,1:]==x[:,:-1])&(x[:,1:]>=0)).any(1)
    if base_ids is not None:
        repeat&=base_ids
    cut=valid&repeat[:,None]
    new=np.where(cut,p,-1);ee=np.where(cut[:,:,None],e,0.)
    y=evaluate(r,new,ee)
    for k in ('consensus','tail'):
        assert np.array_equal(getattr(y,k)[~repeat],r.stable['reference'][~repeat])
    return y
def coverage(r,p,e,mask):
    j=p.clip(min=0)
    a=(p>=0)&(e[:,:,0]>.33)&mask[:,None]
    same=r.component[j]==r.component[:,None]
    return dict(rows=mask.sum(),edges=a.sum(),two=(a.sum(1)>=2).sum(),one=a.any(1).sum(),
      fully_related=(a.sum(1)>=12).sum(),mean_radius=float(e[:,:,0][a].mean()) if a.any() else None,
      own_paper=(a&(r.paper[j]==r.paper[:,None])).sum(),own_scaffold=(a&(r.scaffold[j]==r.scaffold[:,None])).sum(),
      own_component=(a&same).sum(),outside_with_two=((a&~same).sum(1)>=2).sum())
def store(r,name,p,e,x,extra):
    d=dict();summary={}
    for policy in ['consensus','tail']:
        a=getattr(x,policy);b=r.stable['reference']
        assert a.shape==b.shape and (a>=0).all() and (a<20429).all() and (np.diff(np.sort(a,1),axis=1)>0).all()
        assert np.array_equal(a[~r.ok],b[~r.ok])
        j=np.flatnonzero((a!=b).any(1))
        summary[policy]=dict(rows=len(j),sha=dig(a),same_as_release=(a==r.stable[policy]).all())
        d[policy+'_row']=j.astype('<i2');d[policy]=a[j].astype('<i2')
    f=T/'orders'/(name+'.npz');f.parent.mkdir(exist_ok=True)
    if f.exists():
        for k,z in arrays(f).items():assert np.array_equal(z,d[k])
    else:np.savez_compressed(f,**d)
    b=T/'orders'/(name+'.json')
    write(b,dict(method=name,source=sha(Path(__file__)),simulator=sha(HERE/'simulate.py'),geometry=sha(T/'graphs.json'),
            edges=dig(p.astype('<i2')),features=dig(e),summary=summary,file=sha(f),details=extra,
            strata={key:coverage(r,p,e,mask) for key,mask in [('offaxis',r.arm),('supported_late',~r.arm)]}))
    notice(name,[summary[k]['rows'] for k in summary],f.stat().st_size)
def run():
    r=load_models(data())
    info=note(T/'graphs.json')
    assert info['source']==sha(HERE/'graphs.py')
    z=arrays(pin(T/'graphs.npz',info['sha']))
    p=z['full'];e=edges(r,p)
    assert np.array_equal(r.group[r.rep],np.arange(len(r.rep)))
    notice('checking original')
    out=evaluate(r,p,e)
    for key in ('consensus','tail'):
        actual=getattr(out,key);expected=r.stable[key]
        assert np.array_equal(actual,expected),(key,int((actual!=expected).sum()))
    store(r,'full',p,e,out,dict(verified=True))
    for name in ['paper','other_paper','other_component','no_scaffold','eligible_first']+[s for s in z if s.startswith('random_')]:
        if (T/'orders'/(name+'.json')).exists():continue
        peers=z[name];sim=edges(r,peers)
        if name=='paper':
            ok=peers>=0;assert (r.paper[peers][ok]==np.broadcast_to(r.paper[:,None],ok.shape)[ok]).all()
        changes=(peers!=np.where(e[:,:,0]>.33,p,-1)).any(1)
        y=decisions(r,peers,sim,changes)
        for key in ['consensus','tail']:
            getattr(y,key)[~changes]=r.stable[key][~changes]
        store(r,name,peers,sim,y,dict(changed_graph=changes.sum()))
    choices=donors(r);v0=out.gated
    for seed in PLACES:
        old='placebo_'+str(seed)
        if (T/'orders'/(old+'.json')).exists():continue
        replaced=placebo(r,p,seed,choices)
        ok=e[:,:,0]>.33
        delta=recentre(r)[p[ok]]-recentre(r)[replaced[ok]]
        extra=dict(seed=seed,mean_abs_standardized=np.abs(delta).mean(0),standardized_difference=delta.mean(0),
                   equal_count=True,geometry='original',distinct_donors=True)
        v=fusion.corroboration(r.ids,replaced,e,r.known,v0)
        gate=combine(r,v0,v,r.ok&ok.any(1))
        store(r,'vote_'+str(seed),replaced,e,gate,extra)
        y=decisions(r,replaced,e)
        store(r,old,replaced,e,y,extra)
if __name__=='__main__':run()
