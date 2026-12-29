"""A blind transition between assay scores and target rankings.

Order changes require address-free assay evidence for every candidate
including the current leader. Scores do not access the experimental mask.
Conditional disagreement is distinguished from the likelihood of recording
that observation. Slates and mechanisms are fixed before scoring any ranks.
"""
from history_controls22 import *
CHOICES=CONTROL/'rerank'
ARMS=('prior','history','mean','legacy','probability','odds','response_mean','agreement','three','supported','liquidity','guarded','override')
def alternatives(d,sign):
    def raw(v):return v.astype('f8')
    def rel(v):return v-v[:,:1]
    rank=np.arange(1,11,dtype='f8')[None]
    original=d.order
    prior=.65*raw(d.none_survey)+.35*raw(d.combined_survey)
    outside=raw(d.raw[:,:,0]);published=raw(d.raw[:,:,1])
    graph=raw(d.common);response=raw(d.response)
    ancestor=raw(d.none_sign);companion=raw(d.combined_sign)
    witness=.50*raw(d.response_sign)+.50*companion
    consensus=(rel(graph)>0.)&(rel(ancestor)>0.)&(rel(response)>0.)
    disagreement=(rel(graph)>.20)&(rel(ancestor)>.20)
    strong=(rel(ancestor)>.40)&(rel(witness)>.35)
    baseline=(prior[:,:1]>=-.75)&(prior>-.6)
    laboratory=(prior[:,:1]>=0)&(prior>0)
    likelihood=rel(log_expit(prior))
    direct=rel(log_expit(published))
    chemical=rel(log_expit(outside))
    adjusted=rel(log_expit(sign))
    difference=expit(sign)-expit(sign[:,:1])
    distinct=(sign[:,:1]<-.18)&(sign>.14)
    harsh=(sign[:,:1]<-.7)&(sign>.3)
    benefit=adjusted+.73*likelihood+.15*direct.clip(-2.,2.)
    informed=adjusted+.62*likelihood+.13*chemical.clip(-2.,2.)
    contradiction=(d.cp_g+d.cp_l)>=3
    def promote_choice(mask,score,penalty=.7,limit=.15,cap=4):
        enabled=mask&(rank>1.)&(rank<=cap)
        value=np.where(enabled,score-penalty*np.log(rank),-1.e4)
        i=np.arange(len(d.order));winner=value.argmax(1)
        choose=value[i,winner]>limit
        return promote(original,original[i,winner],choose)
    yield 'observed',promote_choice(baseline&distinct,benefit)
    yield 'both',promote_choice(laboratory&distinct,informed,.40,.06)
    yield 'sign',promote_choice(baseline&distinct,adjusted,.64,.20)
    yield 'probable',promote_choice((difference>.44)&(likelihood>-.45),benefit)
    yield 'strict',promote_choice(harsh&consensus,benefit,.80,.25)
    yield 'prior',promote_choice(distinct&strong&disagreement,benefit)
    yield 'signed',promote_choice(distinct&strong&contradiction&baseline,informed,.48,.05)
    yield 'near',promote_choice(distinct&strong&((prior[:,:1]-prior)<.9),benefit,.68,.12,3)
    yield 'clarified',promote_choice(distinct&disagreement&(direct>-.07)&(likelihood>-.16),informed,.54,.10)
    yield 'concordant',promote_choice(consensus&(difference>.32)&baseline,benefit,.64,.18,5)
    yield 'broad',promote_choice(distinct&strong&disagreement,informed,.39,.11,6)
    # Weaker initiative below rank one. Only allow candidates behind a
    # weak nominee to overtake it. Tie order remains unchanged.
    for name,depth,level,increase in [('top',1,-.2,.78),('tail',3,-.10,1.1),('extended',1,.05,1.35)]:
        adjustable=(rank>depth)&(prior>-.55)&(sign<level)
        cost=np.where(adjustable,expit(-sign)-.5,0.)
        reliability=np.where((ancestor<0.)&(graph<0.),1.,.5)
        penalty=increase*cost*reliability
        proposed=np.argsort(np.log(rank)+penalty,axis=1,kind='stable')
        yield name,take(original,proposed)
def issue(source,tag):
    m,h=data(source)
    proofs={};name_keys={}
    for mode,v in m.prepared.items():
        unique={};codes={}
        for arm in ARMS:
            for name,order in alternatives(v,v.scores[arm].astype('f8')):
                eq(np.sort(order,axis=1),np.sort(v.order,axis=1))
                key=arm+'__'+name
                pin=sig(order)
                unique[pin]=order^v.order
                codes[key]=pin
        path=CHOICES/tag/(mode+'.npz')
        npz(path,q=m.q,**unique)
        proofs[mode]=dict(initial=sig(v.order),proposals=codes,artifact=sha(path))
        log(mode,len(codes),len(unique),path.stat().st_size)
    report(CHOICES/tag/'ready.json',dict(source=source,packet=h,code=sha(Path(__file__)),forecasts=proofs))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('tag')
    a=p.parse_args();issue(a.source,a.tag)
