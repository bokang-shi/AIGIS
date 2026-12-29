"""Issue changes from molecule-specific historical pair preferences.

Posteriors can contradict the majority historical sign. Molecular-only
contrasts share no messages with the Joint path. This operator ranks a
fixed member set, without replacing any target or resolving missing signs.
"""
from isomer_experts22 import inputs,LOCATION
from vault import *
from types import SimpleNamespace as NS
from extended_offer22 import packets,promote
import argparse
def full():
    d,mark=inputs();p=LOCATION/'experts/complete.json'
    m=file(p);desc=m['description']
    assert desc['panel']==mark and desc['query_independent']
    check(HERE/'isomer_experts22.py',desc['program'])
    check(LOCATION/'fingerprints/complete.json',desc['vocabulary'])
    X=[];A=[];H=[];names=None;conditions=None;lo=0
    for k,h in sorted(m['files'].items()):
        path=check(p.parent/k,h);spec=file(path)
        assert spec['description']==desc and spec['interval'][0]==lo
        j=spec['interval'][1]
        eq(spec['predict'],[d.requests[lo],d.requests[j]])
        eq(spec['historical'],[d.ptr[lo],d.ptr[j]])
        v=read(check(path.with_suffix('.npz'),spec['metrics']))
        if names is None:names=v['labels'];conditions=v['metrics']
        eq(names,v['labels']);eq(conditions,v['metrics'])
        X.append(v['active']);A.append(v['diagnosis']);H.append(v['held'])
        lo=j
    assert lo==len(d.pair)==m['pairs']
    d.x=np.vstack(X);d.a=np.vstack(A);d.names=names;d.conditions=conditions
    d.cv=np.concatenate(H)
    d.key=np.repeat(d.pair,np.diff(d.requests))*N+d.query
    assert np.all(np.diff(d.key)>0)and len(d.key)==len(d.x)==m['calls']
    assert np.isfinite(d.x).all()and np.isfinite(d.a).all()
    d.receipt=sha(p)
    return d
def pair_cards(d):
    c={k:d.a[:,j]for j,k in enumerate(d.conditions)}
    x={k:d.x[:,j]for j,k in enumerate(d.names)}
    expand=lambda value:np.repeat(value,np.diff(d.requests))
    core=.50*x['regression']+.26*x['balanced']+.24*x['shape']
    majority=(np.sign(x['regression'])+np.sign(x['balanced'])+np.sign(x['shape']))
    fields=dict(primary=core,pure=x['regression'],strict=x['strict'],shape=x['shape'],balanced=x['balanced'],
        prior=x['history'],all=majority,
        local=.50*x['ensemble_average']+.24*x['stereo_average']+.26*x['paths_average'],
        maximum=x['ensemble_margin'],stereo=x['stereo_margin'],path=x['paths_margin'],
        directed=x['torsions_margin'],groups=x['family_margin'])
    aux=dict(size=expand(c['n']),blocks=expand(c['blocks']),auc=expand(c['auc']),
       error=expand(c['brier']),valid=expand(c['strict_valid']),uncertainty=x['uncertainty'],
       nearness=x['ensemble_closest'],saturation=x['effective'],fraction=expand(c['n']/d.stats.sum(1)))
    return fields,aux
def votes(d,a,b,q,cached,join=False):
    left=np.minimum(a,b).astype('i8')*P+np.maximum(a,b)
    address=left*N+q[:,None]
    loc=np.searchsorted(d.key,address).clip(max=len(d.key)-1)
    ok=(d.key[loc]==address)&(a!=b)
    sign=np.where(a<b,1.,-1.).astype('f')
    signed,common=cached
    value={k:np.where(ok,x[loc]*sign,0.)for k,x in signed.items()}
    value.update({k:np.where(ok,x[loc],0.)for k,x in common.items()})
    value['present']=ok
    if join:
        # Eligibility depends on the neighbour's own ordered list only.
        # Lookup is restricted again below even if another cached ballot
        # happened to request this pair for that neighbour.
        from extended_offer22 import packets
        source=packets(q)['joint'][q]
        index,weight=bags()
        contacts=index[q];alpha=weight[q];alpha/=(alpha.sum(1,keepdims=True).clip(min=.0001))
        def members(board,ids):
            hit=(board[:,None]==ids[:,:,None])
            return np.where(hit.any(2),hit.argmax(2),K)
        support=np.zeros_like(sign)
        all_={key:np.zeros_like(sign)for key in ('primary','local','maximum')}
        for j in range(contacts.shape[1]):
            donor=contacts[:,j];row=np.searchsorted(q,donor);eq(q[row],donor)
            board=source[row]
            i=members(board,a);t=members(board,b)
            lo=np.minimum(i,t);hi=np.maximum(i,t)
            permitted=((lo==0)&(hi<K))|((lo<3)&(hi<7))
            code=left*N+donor[:,None]
            lookup=np.searchsorted(d.key,code).clip(max=len(d.key)-1)
            live=permitted&ok
            assert np.all(d.key[lookup[live]]==code[live])
            mass=live*(.5/contacts.shape[1]+.5*alpha[:,j,None])
            support+=mass
            for key in all_:all_[key]+=mass*sign*signed[key][lookup]
        for key,net in all_.items():
            value[key]=(value[key]+1.6*net)/(1.+1.6*support)
        value['joined']=support
    return NS(**value)
def scores(y):
    known=y.present&(y.size>=LOWER_CLIP)
    enough=known&(y.blocks>=4)&(y.auc>=.65)&(y.error<.25)
    transfer=known&(y.blocks>=4)&(y.auc>=.78)&(y.error<.21)
    with_context=(y.nearness>.29)&(y.uncertainty<.98)
    nearby=y.local>.36
    # Directional nearest-class evidence cannot be manufactured by a
    # different historical prevalence among measured molecules.
    agreement=(y.maximum>.025)&((y.stereo>.015)|(y.path>.04)|(y.directed>.035))
    consistent=y.all>2.5
    reversal=(y.prior<-.10)&(y.primary>0.)
    improvement=y.primary-y.prior
    independent=(y.strict>.10)&(y.valid>0.)
    raw=.62*y.primary+.23*y.local+.15*np.tanh(6.*y.maximum)
    advantage=.65*improvement+.35*(y.local-y.prior)
    slope=.60*raw+.40*advantage
    mix=raw+.17*advantage
    contrast=transfer&with_context&agreement&nearby&reversal
    close=transfer&with_context&agreement&consistent
    ballots={}
    def add(key,r,allow,launch,decay=.11):
        ballots[key]=(r,allow&known,launch,decay)
    add('raw',raw,known,.15)
    add('vetted',raw,enough&with_context,.18)
    add('assured',mix,close&nearby,.26)
    add('conditional',mix,close&independent,.26)
    add('strict',y.strict,transfer&independent&nearby,.28)
    add('cross',slope,contrast,.18)
    add('specific',advantage,contrast&independent,.22)
    add('minority',slope,enough&reversal&agreement,.18)
    add('opposite',slope,known&reversal&nearby&consistent,.16)
    add('local',y.local,enough&agreement&reversal&with_context,.48)
    add('profile',slope,enough&(y.prior<.1)&agreement&nearby,.16)
    add('control',y.prior,enough,.42)
    add('history',mix,transfer&independent&consistent&(y.fraction>.4),.42)
    add('robust',raw,transfer&nearby&agreement&independent,.48)
    add('anchored',raw,transfer&nearby&agreement&(y.nearness>.54)&independent,.32)
    add('definite',raw,transfer&nearby&agreement&independent&consistent&(y.fraction>.55),.50)
    return ballots
LOWER_CLIP=10
def propose(d,key,src,q,pool):
    candidates=src[:,1:]
    contrast=votes(d,candidates,src[:,:1],q,pool,key=='peers')
    rows=np.arange(len(q))
    cost=np.log1p(np.arange(1,K))
    panel=scores(contrast);saved={}
    for name,(score,mask,level,drag)in panel.items():
        merit=score-drag*cost
        take=np.where(mask,merit,-1.e5).argmax(1)
        accept=mask[rows,take]&(merit[rows,take]>level)
        selected=promote(src,candidates[rows,take],accept)
        eq(np.sort(src,1),np.sort(selected,1))
        saved[name]=selected
    return saved
def issue():
    d=full();q=np.flatnonzero(roster()['safe'])
    m=packets(q);pool=pair_cards(d)
    seals={}
    for mode,which in [('ind','ind'),('joint','joint'),('peers','joint')]:
        base=m[which][q]
        issued=propose(d,mode,base,q,pool)
        for a in issued.values():checkorder(a,roster()['eligible'])
        folder=LOCATION/'orders'
        target=folder/(mode+'.npz')
        npz(target,q=q,**{k:x^base for k,x in issued.items()})
        seals[mode]=dict(source=which,base=sig(base),orders={k:sig(x)for k,x in issued.items()},
               changed={k:int((x[:,0]!=base[:,0]).sum())for k,x in issued.items()},file=sha(target))
        log('issued',mode,len(issued),seals[mode]['changed'])
    report(folder/'seal.json',dict(inference=sha(Path(__file__)),history=d.receipt,original=sha(HERE/'extended_offer22.py'),
            issuer=sha(HERE/'dock22.py'),slates=seals))
if __name__=='__main__':issue()
