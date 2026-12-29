"""Portable fixed-axis historical corrections, with optional W arbitration.

Inputs use zero-based historical master IDs. For Independent, challenger
has shape [n,10,2,2], with axes in the order query, gain slot, model
(combined, biological), logit (report, conditional activity). The leader
has the analogous [n,1,2,2] layout. For Joint the caller must guarantee
within-library, non-overlapping molecular owners. No raw query identity,
development labels or group membership enters the historical scores.
"""
import numpy as np
from scipy.special import bdtrc,expit
from types import SimpleNamespace as NS
from hashlib import sha256
from pathlib import Path
K=10
def position(menu,target):
    return np.where(menu[:,None,:]==target[:,:,None],np.arange(K,dtype='i2')+1,K+1).min(2)
def confidence(wins,losses):
    count=wins+losses
    p=np.ones(wins.shape,'f8')
    a=wins>0
    p[a]=bdtrc(wins[a]-1,count[a],.5)
    return p
def pool(sign,idx,candidate,former):
    """One sign vote per owner. Missing both gives no vote."""
    n=len(candidate)
    support=np.zeros(n,'i2')
    for j in range(idx.shape[1]):
        other=sign[idx[:,j]]
        x=position(other,candidate[:,None])[:,0]
        y=position(other,former[:,None])[:,0]
        support+=(x<y)
    return support
def concordance(gain,base,rank,sign):
    return (position(base,gain)>K)&(position(rank,gain)<=K)&(position(sign,gain)<=K)
def personal(d,base,rank,sign,inc,history):
    valid=d!=inc[:,:1]
    w=history[d,inc[:,:1]]
    loss=history[inc[:,:1],d]
    p=confidence(w,loss)
    aliases=concordance(d,base,rank,sign)
    return NS(valid=valid,wins=w,losses=loss,p=p,novel=aliases,sign=position(sign,d),prior_sign=position(sign,inc[:,:1]),prior_rank=position(rank,inc[:,:1]),prior_gain=position(d,inc[:,:1]))
def _network(ids,allowed,owners,region):
    if ids.ndim!=2 or len(ids)!=len(allowed) or ids.min()<0 or ids.max()>=len(ids):raise ValueError('neighbour addresses')
    if owners is None or region is None:raise ValueError('owner and library labels required')
    peers=ids[allowed]
    if not allowed[peers].all():raise ValueError('excluded sender')
    if not (region[allowed,None]==region[peers]).all():raise ValueError('cross-library edge')
    if not (owners[allowed,None]!=owners[peers]).all():raise ValueError('self edge')
    if not (np.diff(np.sort(owners[peers],axis=1),axis=1)>0).all():raise ValueError('repeated owner')
def calculate(inc,base,gain,rank,sign,allowed,history,neighbors=None,owners=None,region=None,
              *,alpha=.001,fraction=1./3,preference=.50,minimum=6):
    n=len(inc);q=np.arange(n)
    if history.ndim!=2 or history.shape[0]!=history.shape[1] or allowed.shape!=(n,) or allowed.dtype!=bool:
        raise ValueError('history and eligibility shapes')
    for v in (inc,base,gain,rank,sign):
        if not v.shape==(n,K) or v.dtype.kind not in 'iu':raise ValueError('expected a ten')
        if not np.all((v>=0)&(v<len(history))) or not (np.diff(np.sort(v,axis=1),axis=1)>0).all():
            raise ValueError('target addresses')
    f=personal(gain,base,rank,sign,inc,history)
    admitted=(f.p<=alpha)&((f.wins+f.losses)>=minimum)&f.valid&allowed[:,None]
    support=f.novel.astype('i2')
    if neighbors is None:
        # Require molecular and historical indications in the same direction.
        admitted&=f.novel&(f.sign<f.prior_sign)&(f.prior_gain<=3)&(f.prior_rank<=3)
        size=1
    else:
        _network(neighbors,allowed,owners,region)
        size=neighbors.shape[1]
        support=np.zeros_like(support)
        recipients=allowed&(size>=6)
        reference=gain[recipients]
        for j in range(size):
            g=neighbors[recipients,j]
            support[recipients]+=((reference[:,:,None]==gain[g,None,:])&f.novel[g,None,:]).any(2)
        admitted&=recipients[:,None]&(support>=size*fraction-1.e-6)
    score=(support.astype('f')/max(1,size) + .05*(f.wins-f.losses)/(f.wins+f.losses+4.) +
           .15*np.power(np.arange(1,K+1)[None]*position(rank,gain)*f.sign,-.25)*f.novel +
           .03*np.exp(.32*(1.-f.sign))*(f.sign<=K))
    gain_slot=np.where(admitted,score,-100.).argmax(1)
    candidate=gain[q,gain_slot]
    vote=admitted.any(1)
    if neighbors is None:
        second=(f.sign[q,gain_slot]<f.prior_sign[:,0]).astype('i2')
    else:
        second=pool(sign,neighbors,candidate,inc[:,0])
        vote&=second>=size*preference-1.e-6
    source=position(inc,candidate[:,None])[:,0]
    columns=np.broadcast_to(np.arange(K),(n,K)).copy()
    columns-=(columns<source[:,None])&(columns>=1)&vote[:,None]
    proposal=np.take_along_axis(inc,columns,axis=1)
    proposal[vote,0]=candidate[vote]
    return NS(orders=proposal,changed=vote,slot=gain_slot,rival=candidate,previous=source,confidence=f.p[q,gain_slot],
              nomination=support[q,gain_slot],sign=second,wins=f.wins[q,gain_slot],losses=f.losses[q,gain_slot])

FIELDS=('all','exact','aligned','numeric','same_class','scaffolds','papers','independent',
        'peak_active','peak_matched','votes_matched','votes_active')
def lookup(ledger,a,b):
    k=a.astype('i8')*int(ledger['size'])+b
    keys=ledger['keys']
    if not len(keys):return NS(**{f:np.zeros_like(k)for f in FIELDS})
    j=np.searchsorted(keys,k).clip(max=len(keys)-1)
    return NS(**{f:np.where(k==keys[j],ledger[f][j],0)for f in FIELDS})
def apply_switch(incumbent,candidate,flag):
    src=position(incumbent,candidate[:,None])
    valid=flag&(src[:,0]>1)
    cols=np.broadcast_to(np.arange(K),incumbent.shape).copy()
    cols-=(cols<src)&(cols>=1)&valid[:,None]
    out=np.take_along_axis(incumbent,cols,1)
    out[valid,0]=candidate[valid]
    return out
def proposals(incumbent,base,gain,rank,sign,enabled,ledger,challenger,leader):
    n=len(gain);size=ledger['size']
    if enabled.shape!=(n,)or enabled.dtype!=bool:raise ValueError('eligibility')
    for a in (incumbent,base,gain,rank,sign):
        if a.shape!=(n,K)or a.dtype.kind not in 'iu' or not np.logical_and(a>=0,a<size).all():
            raise ValueError('candidate range')
        if not (np.diff(np.sort(a,axis=1),axis=1)>0).all():raise ValueError('duplicate candidates')
    if challenger.ndim!=4 or challenger.shape[:2]!=(n,K)or challenger.shape[2]==0 or challenger.shape[3]!=2:
        raise ValueError('candidate logits')
    if leader.shape!=(n,1,*challenger.shape[2:]):raise ValueError('leader logits')
    if not(np.isfinite(challenger).all()and np.isfinite(leader).all()):raise ValueError('non-finite logits')
    a=incumbent[:,:1]
    win=lookup(ledger,gain,a);loss=lookup(ledger,a,gain)
    probability=confidence(win.all,loss.all)
    support=win.all+loss.all
    prior=np.log((win.all+.5)/(loss.all+.5))
    genuine=(win.aligned>loss.aligned)&(win.same_class>=3)&(win.same_class>loss.same_class)
    paper=win.same_class>=2*np.maximum(1,loss.same_class)
    numeric=(win.exact>loss.exact)&(win.numeric>loss.numeric)
    core=win.scaffolds>loss.scaffolds
    valid=(win.all>loss.all)&(support>=6)&(probability<=.001)&(gain!=a)
    nominated=(position(base,gain)>K)&((position(rank,gain)<=K)|(position(sign,gain)<=K))
    anchored=(position(gain,a)<=3)&(position(rank,a)<=3)
    change=challenger.astype('f')-leader.astype('f')
    conditional=change[:,:,:,1].mean(2)
    report=change[:,:,:,0].mean(2)
    minimum=change[:,:,:,1].min(2)
    activity=challenger[:,:,:,1].astype('f').mean(2)
    gate=(activity>0.)&(minimum>-.75)
    order=np.arange(1,K+1)[None]
    score=conditional+.25*prior.clip(-2.,2.)+.05*report-.02*order
    return NS(incumbent=incumbent,gain=gain,valid=valid&enabled[:,None],genuine=genuine,paper=paper,
        numeric=numeric,core=core,nominated=nominated,anchored=anchored,gate=gate,score=score,minimum=minimum,
        activity=activity,conditional=conditional,coverage=report,prior=prior,probability=probability)
def decide(p,without=()):
    mask=p.valid.copy()
    for name in ('genuine','paper','numeric','core','nominated','anchored'):
        if name not in without:mask&=getattr(p,name)
    j=np.where(mask,p.score,-1.e6).argmax(1);q=np.arange(len(j));pick=q,j
    decision=mask.any(1)
    if 'gate'not in without:decision&=p.gate[pick]
    target=p.gain[pick]
    out=apply_switch(p.incumbent,target,decision)
    return NS(orders=out,changed=decision,candidate=target,slot=j,preference=p.score[pick],
         probability=p.probability[pick],minimum=p.minimum[pick],activity=p.activity[pick])

def load(path,digest):
    """Validate the private aggregate counts, loading no assay or query records."""
    p=Path(path)
    if sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('ledger SHA256')
    with np.load(p,allow_pickle=False)as z:
        y={k:z[k]for k in ('keys','size',*FIELDS)}
    key=y['keys'];width=int(y['size'])
    if (width!=2637 or key.ndim!=1 or not(len(key)>0 and key.min()>=0 and key.max()<width**2)
        or np.any(np.diff(key)<=0)or np.any(key//width==key%width)):raise ValueError('ledger format')
    for k in FIELDS:
        if (y[k].dtype.kind!='i'or y[k].shape!=key.shape or np.any(y[k]<0)or
             np.any(y[k]>y['all'])):raise ValueError('historical count')
    return y
def background(ledger):
    size=int(ledger['size'])
    table=np.zeros((size,size),'i4')
    table.flat[ledger['keys']]=ledger['all']
    return table
def published(ledger,target,old,selected):
    w=lookup(ledger,target,old);l=lookup(ledger,old,target)
    valid=(confidence(w.all-w.peak_active,l.all)<=.01)&(confidence(w.aligned-w.peak_matched,l.aligned)<=.05)
    multiple=(confidence(w.votes_active,l.votes_active)<=.05)&(confidence(w.aligned,l.aligned)<=.01)
    attested=(w.votes_matched>l.votes_matched)&((w.votes_matched+l.votes_matched)>=5)
    endorsement=expit(selected[:,:,1].astype('f')).mean(1)
    coverage=expit(selected[:,:,0].astype('f')).mean(1)
    return valid&multiple&attested&(endorsement>=.75)&(coverage>=.01)
def alternative(incumbent,enabled,ledger,native,utility,chemistry):
    n=len(incumbent);size=int(ledger['size'])
    if native.ndim!=2 or len(native)!=n or native.shape!=utility.shape or native.dtype.kind!='i':
        raise ValueError('native slate')
    if chemistry.shape!=(*native.shape,7):raise ValueError('expected seven chemistry outputs')
    valid=(native>=0)&enabled[:,None]
    if not np.all(native[valid]<size)or not np.isfinite(chemistry[valid]).all()or not np.isfinite(utility[valid]).all():
        raise ValueError('native range or features')
    y=np.where(valid,native,0)
    lead=incumbent[:,:1]
    known=valid&(y==lead)
    valid&=(y!=lead)&known.any(1,keepdims=True)
    j=np.arange(n)[:,None]
    idx=j,known.argmax(1)[:,None]
    cost=utility[idx]-utility
    a=lookup(ledger,y,lead);b=lookup(ledger,lead,y)
    strong=(a.all>b.all)&(a.all+b.all>=6)&(confidence(a.all,b.all)<=.001)
    corroborated=(a.scaffolds>b.scaffolds)&(a.exact>b.exact)&(a.aligned>b.aligned)
    reports=(a.same_class>=2)&(a.same_class>=2*np.maximum(1,b.same_class))
    multiple=(a.papers>=3)&(a.independent>=2*np.maximum(1,b.independent))
    odds=np.log((a.all+.5)/(b.all+.5))
    act=chemistry[:,:,1].astype('f')
    sign=chemistry[:,:,3].astype('f')
    scientific=(act[idx]-act>=4.)&(act[idx]>=-1.)&(a.numeric>b.numeric)&(cost<=1.)
    eligible=valid&strong&corroborated&reports&multiple&scientific
    priority=odds-.24*cost+.05*sign
    select=np.where(eligible,priority,-1.e6).argmax(1)
    row=np.arange(n),select
    return y[row],eligible.any(1)&(sign[row]>=1.)
def independent(incumbent,base,gain,rank,sign,enabled,ledger,challenger,leader,*,
                native=None,utility=None,chemistry=None):
    if challenger.shape[2:]!=(2,2):raise ValueError('two aligned evidence arms required')
    result=decide(proposals(incumbent,base,gain,rank,sign,enabled,ledger,challenger,leader))
    signed=published(ledger,result.candidate,incumbent[:,0],challenger[np.arange(len(gain)),result.slot])
    main=result.changed&signed
    fallback=np.zeros_like(main);target=result.candidate
    if any(v is not None for v in (native,utility,chemistry)):
        if any(v is None for v in (native,utility,chemistry)):raise ValueError('provide all three W quantities')
        second,accept=alternative(incumbent,enabled,ledger,native,utility,chemistry)
        fallback=accept&~main
        target=np.where(fallback,second,target)
    changed=main|fallback
    return NS(orders=apply_switch(incumbent,target,changed),changed=changed,
              candidate=target,primary=main,secondary=fallback)
def joint(incumbent,base,gain,rank,sign,enabled,ledger,neighbors,owners,region,*,fraction=1./3,alpha=.01):
    if not len(incumbent)or not enabled.any()or neighbors is None or neighbors.shape[1]<6:
        return NS(orders=incumbent.copy(),changed=np.zeros(len(incumbent),bool),candidate=incumbent[:,0])
    result=calculate(incumbent,base,gain,rank,sign,enabled,background(ledger),neighbors,owners,region,
                     alpha=alpha,fraction=fraction)
    return NS(orders=result.orders,changed=result.changed,candidate=result.rival)
