"""Test independent challenger evidence from frozen, disjoint graph forecasts.

The compact posterior cache stores overlapping forecasts for different
library states. Only the caller's existing order and this model's own top
24 are inspected. An unavailable measurement leaves the candidate in place.
"""
from vault import *
from extended_pairs22 import ledger,cell
from dock22 import align,get_rank,promote
from scipy.special import logit,expit,log_expit
from types import SimpleNamespace as NS
from analogues22 import baseline
import argparse
HOME=OUT/'retrospective'
PICK=HOME/'proposal'
def release(name):
    location=HOME/name
    meta=max(location.glob('e*.json'),key=lambda p:int(p.stem[1:]))
    note=file(meta);protocol=note['protocol'];params=protocol['method']
    assert params['name']==name and params['epochs']==note['epoch']
    for k,h in protocol['scripts'].items():check(HERE/k,h)
    for k,h in note['files'].items():check(location/k,h)
    d=read(meta.with_suffix('.npz'))
    z=roster();q=d['q']
    eq(q,np.flatnonzero(z['safe']));eq(z['eligible'],d['eligible'])
    assert sig(d['ids'])==note['menu']
    union=read(check(OUT/'calibrations/roster.npz',protocol['screen']))
    eq(q,union['q']);eq(union['eligible'],z['eligible'])
    offers={str(k):d['ids'][:,i]for i,k in enumerate(d['heads'])}
    lead='combined'if 'combined'in offers else 'cp'
    ids=np.column_stack([union['ids'],offers[lead][:,:24]])
    assert d['logits'].shape==(len(q),ids.shape[1],8)
    return NS(q=q,keys=ids,offers=offers,lead=lead,values=d['logits'],receipt=sha(meta))
def packets(q):
    variants=baseline('disjoint')
    path=OUT/'village/secured/orders.json'
    note=file(path)
    old=variants['joint']
    assert sig(old)==note['primary']
    label='atom__primary_secondary'
    raw=read(check(path.with_suffix('.npz'),note['forecasts']),'q',label)
    eq(raw['q'],q)
    atom=old.copy();atom[q]^=raw[label]
    assert sig(atom[q])==note['results'][label]
    return {'ind':variants['ind'],'joint':atom}
def gather(d,target):
    mask=align(d.keys,target,False)
    row=np.arange(len(d.q))[:,None]
    valid=mask>=0
    eq(d.keys[row,mask][valid],target[valid])
    raw=d.values[row,mask].astype('f')
    return np.where(valid[:,:,None],raw,0.),valid
def probabilities(raw):
    r,a,s,h,b,w,p,t=np.moveaxis(raw,2,0)
    score=lambda u,v,prob:np.logaddexp(log_expit(u),log_expit(v)+log_expit(prob))-.69314718
    # Optimisation may correlate ranks and measurement incidence, so use
    # the direct and factorised active predictions as separate controls.
    return NS(cp=score(a,r,s),wide=score(b,h,w),sign=s,alternate=w,potency=p,report=r,
         other=h,broad=t,direct=a,external=b,response=log_expit(r)+log_expit(s))
def leader(d,raw,valid,order,profiles):
    x=probabilities(raw)
    col=np.arange(10,dtype='f')
    ranks=np.log1p(col)
    i=np.arange(len(order))
    def delta(x):return x-x[:,:1]
    agreement=(delta(x.sign)>1.3)&(delta(x.alternate)>.3)
    disagreement=(x.sign[:,:1]<-.15)&(x.sign>.7)
    enabled=valid&valid[:,:1]&(col>0)
    cp=delta(x.cp);wide=delta(x.wide)
    exposure=delta(x.report)
    dose=delta(x.potency)
    sign=delta(log_expit(x.sign))
    votes=delta(log_expit(x.alternate))
    rank_cp=get_rank(order,d.offers['cp'])
    rank_w=get_rank(order,d.offers.get('wide',d.offers['cp']))
    proposals={}
    def make(name,eligible,score,margin=0.,width=5):
        live=eligible&enabled&(col<width)
        control=score-ranks
        index=np.where(live,control,-1.e5).argmax(1)
        select=live[i,index]&(control[i,index]>margin)
        offers=order[i,index]
        proposals[name]=promote(order,offers,select)
    standard=.28*cp.clip(-5.,5.)+.14*exposure.clip(-3.,3.)+.84*sign.clip(-3.,3.)
    confidence=.24*cp.clip(-5.,5.)+.18*wide.clip(-5.,5.)+.70*sign.clip(-3.,3.)+.28*votes.clip(-3.,3.)
    make('visible',agreement,confidence,.14)
    make('neutral',disagreement,standard,.20)
    make('rescue',agreement&disagreement,confidence,.18)
    make('strict',agreement&disagreement&(dose>0.)&(cp>0.),confidence,.32)
    make('top',agreement&(rank_cp==1)&(rank_w<=3),confidence,.12)
    make('local',disagreement&(rank_cp==1)&(cp>0.),standard,.06)
    make('potency',disagreement&(dose>.35),standard+.5*dose,.38)
    make('conditional',disagreement&(exposure>-.4),sign,.30)
    make('signs',agreement&disagreement,.65*sign+.35*votes,.40)
    make('breadth',agreement&(rank_cp<=2)&(rank_w<=4)&(dose>0.),confidence,.25,8)
    # A matched historical molecule with opposing measurements gives
    # independent receptor-pair evidence. Exclude unsigned observations.
    first=order[:,:1]
    votes0={};mass={}
    for label,hist in vars(profiles).items():
        if label=='digest':continue
        _,f,b,_=cell(hist,order,first)
        votes0[label]=(f-b)/np.sqrt(f+b+2.)
        mass[label]=f+b
    paired=votes0['cp']+.6*votes0['w']
    stable=(paired>1.)&(mass['cp']+mass['w']>=4)
    make('preference',stable&disagreement,standard+.18*paired,.12)
    make('measured',stable&agreement&(rank_cp<6),confidence+.20*paired,.16)
    make('minority',(paired<-.9)&agreement&disagreement&(dose>0.),confidence,.18)
    return proposals
def tail(d,source,profiles):
    candidates=d.offers[d.lead][:,:24]
    y=np.column_stack([source,candidates])
    z,valid=gather(d,y)
    x=probabilities(z)
    rank=get_rank(y,d.offers['cp'])
    # The two historical heads preserve separate response definitions.
    # A strong prediction on the unsigned source contributes to neither.
    cp=.68*x.cp+.32*x.response
    act=.80*cp+.20*x.wide
    sign=log_expit(x.sign)
    response=expit(x.sign)
    wide=expit(x.alternate)
    weak=expit(x.report)*(1.-response)
    listed=align(source,candidates,False)>=0
    cols=np.arange(10)
    indices=np.arange(len(source))
    result={}
    def issue(tag,score,code,depth=5,steps=2):
        live=valid[:,:10]&(cols>=depth)
        free=valid[:,10:]&~listed
        current=source.copy()
        for _ in range(steps):
            a=np.where(free,score[:,10:],-1.e6).argmax(1)
            b=np.where(live,score[:,:10],1.e6).argmin(1)
            challenger=(indices,10+a);existing=(indices,b)
            active_gain=act[challenger]-act[existing]
            sign_gain=response[challenger]-response[existing]
            other_gain=wide[challenger]-wide[existing]
            difference=score[challenger]-score[existing]
            weak_delta=weak[existing]-weak[challenger]
            enough=live[existing]&free[indices,a]
            risk=(sign_gain>.21)&(response[existing]<.5)&(active_gain>-.3)
            improved=(active_gain>1.3)&(sign_gain>.06)&(response[challenger]>.60)
            protect=(other_gain>-.01)&(sign_gain>.36)&(active_gain>.4)
            selected=(rank[challenger]<=10)&(difference>1.)
            if code=='active':allow=improved
            elif code=='weak':allow=risk&(weak_delta>.002)
            elif code=='balanced':allow=protect|(improved&selected&(other_gain>.0))
            elif code=='restore':allow=selected&(rank[challenger]<=3)&(active_gain>2.)&(sign_gain>-.06)
            elif code=='poor':allow=selected&(other_gain>.05)&risk
            elif code=='certain':allow=protect&improved&selected
            else:raise ValueError(code)
            go=enough&(difference>.6)&allow
            current[indices[go],b[go]]=candidates[indices[go],a[go]]
            live[indices[go],b[go]]=False
            free[indices,a]=False
        eq(current[:,:depth],source[:,:depth])
        result[tag+'_'+code]=current
    for code in ('active','weak','balanced','restore','poor','certain'):
        issue('sign',act+.9*sign,code)
        issue('agreement',act+.80*sign+.55*log_expit(x.alternate),code,3)
        issue('measured',cp+.35*sign-2.8*weak,code,5,1)
    return result
def seal(name):
    d=release(name)
    x=packets(d.q)
    proof=ledger()
    book={}
    for key,v in x.items():
        base=v[d.q]
        raw,known=gather(d,base)
        first=leader(d,raw,known,base,proof)
        late=tail(d,base,proof)
        rows={**{'lead_'+k:value for k,value in first.items()},**{'tail_'+k:value for k,value in late.items()}}
        for k,order in rows.items():
            checkorder(order,roster()['eligible'])
            if k.startswith('tail_'):eq(base[:,:3],order[:,:3])
        p=PICK/name/(key+'.npz')
        npz(p,q=d.q,**{k:v^base for k,v in rows.items()})
        book[key]=dict(array=sha(p),initial=sig(v),orders={k:sig(y)for k,y in rows.items()})
        log('staged',name,key,len(rows),p.stat().st_size)
    report(PICK/name/'issued.json',dict(source=sha(Path(__file__)),model=d.receipt,experiment=name,
        historical=proof.digest,slates=book))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('models',nargs='+')
    for name in p.parse_args().models:seal(name)
