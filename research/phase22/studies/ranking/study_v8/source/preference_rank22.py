"""Attempt rank transfer of blind assay preferences onto the issued slates.

Every challenger is compared with its current leader in the same query.
The gate chooses graph-only or combined logits by C/P history, with an
independently confirmed variant. No activity list is consulted in this
stage. The simple proposal retains every candidate in its original set.
"""
from preference_issue22 import *
from extended_offer22 import packets,gather,release,promote
from scipy.special import expit,log_expit
from types import SimpleNamespace as NS
from collections import defaultdict
D=DEST/'challenge'
def response():
    p=TESTS/'response.json';m=file(p)
    check(HERE/'extended_response22.py',m['source'])
    check(HERE/'portable/signed_tail22.py',m['module'])
    a=read(check(p.with_suffix('.npz'),m['file']),'strict','keys')
    assert sig(a['strict'])==m['models']['strict']['values']
    assert sig(a['keys'])==m['keys']and np.all(np.diff(a['keys'])>0)
    return NS(keys=a['keys'],values=a['strict'],receipt=sha(p))
def pair_source(r,q,ids):
    key=q[:,None]*P+ids
    j=np.searchsorted(r.keys,key)
    eq(r.keys[j],key)
    return r.values[j].astype('f')
def comparison(s,old,r,p):
    g,ok=gather(s,old)
    raw=pair_source(r,s.q,old)
    paired,dose=raw.transpose(2,0,1)
    report,direct,sign,w_report,w_utility,w_sign,px,other=g.transpose(2,0,1)
    ga,gp,gn,gw=cell(p.cp,old,old[:,:1])
    wa,wp,wn,ww=cell(p.w,old,old[:,:1])
    confirmed=(np.minimum(gp,gn)>=2)&(np.minimum(wp,wn)>=2)
    return NS(a=direct,test=report,sign=sign,z=paired,weak=w_sign,logit=w_utility,
        dose=dose,px=px,reported=w_report,b=other,valid=ok,count=gp+gn,minority=np.minimum(gp,gn),
        full=ga+gp+gn+gw,prior=np.log((gp+1.)/(gn+1.)),wprior=np.log((wp+1.)/(wn+1.)),
        confirmed=confirmed)
def policies(x,source):
    free=np.arange(K)>0
    allowed=x.valid&x.valid[:,:1]&free
    i=np.arange(len(source));rank=np.log1p(np.arange(K))
    candidates={}
    def delta(x):return x-x[:,:1]
    report=delta(x.test)
    direct=delta(x.a)
    dose=delta(x.dose)
    potency=delta(x.px)
    score_w=delta(x.weak)
    sign_w=delta(log_expit(x.weak))
    for name,gate in (
        ('repeated',x.minority>=2),('confirmed',x.confirmed),('all',np.ones_like(allowed)),
        ('none',np.zeros_like(allowed))):
        choice=.5*gate
        first=(1.-choice)*x.sign[:,:1]+choice*x.z[:,:1]
        follow=(1.-choice)*x.sign+choice*x.z
        margin=follow-first
        if name=='repeated':np.testing.assert_allclose(margin,contrast(delta(x.sign),delta(x.z),x.minority,x.minority),atol=.00001)
        active=expit(follow)
        previous=expit(first)
        improve=active-previous
        gain=log_expit(follow)-log_expit(first)
        unhelpful=(first<0.)&(follow>0.)
        positive=(first<-.45)&(follow>.45)
        strong=(first<-1.)&(follow>1.)
        evidence=(x.full>=5)&(x.count>=2)
        particular=(delta(x.sign)>.20)&(delta(x.z)>.20)
        dual=(score_w>.10)&(delta(x.a)>-.30)
        enough=(report>-.45)&(direct>-.6)
        same=(x.prior>=0.)&(x.wprior>=0.)
        majority=(x.prior>.40)&(x.wprior>=-.5)
        standard=.65*gain+.18*report.clip(-3.,3.)+.26*direct.clip(-3.,3.)+.20*sign_w
        selective=.72*gain+.18*margin.clip(-4.,4.)+.16*score_w.clip(-2.,2.)+.10*dose.clip(-2.,2.)
        def offer(tag,eligible,value,threshold=.10,limit=4):
            live=allowed&eligible&(np.arange(K)<limit)
            cost=value-rank
            better=np.where(live,cost,-1.e6).argmax(1)
            go=live[i,better]&(cost[i,better]>threshold)
            candidates[name+'__'+tag]=promote(source,source[i,better],go)
        offer('measured',evidence&positive,standard)
        offer('balanced',evidence&positive&particular&enough,standard)
        offer('agreed',strong&particular&dual&enough,standard,.20)
        offer('history',majority&unhelpful&evidence&particular,standard)
        offer('dual',strong&dual&(potency>0.)&(x.full>=15),standard,.25)
        offer('close',positive&particular&dual&same&evidence,selective,.2,2)
        offer('strong',strong&particular&dual&same&evidence&enough,selective,.3,3)
        offer('observed',strong&particular&dual&evidence,selective,.24,4)
        offer('conditional',strong&particular&enough,selective,.20)
        offer('distance',strong&(score_w>.20)&(improve>.60),selective,.25)
        offer('disagree',strong&enough&~evidence&dual,standard,.20,3)
        offer('narrow',positive&dual&enough&(dose>0.)&(potency>0.),standard,.25,2)
        offer('unconstrained',True,margin*.7,-.05,10)
        # Stability control with no membership changes. Opponent support
        # uses the first distinct listed candidate as a fixed reference.
        w=choice.copy();w[:,0]=choice[:,1]
        scalar=(1.-w)*x.sign+w*x.z
        error=log_expit(scalar)
        for key,scale,held in [('suffix',.44,3),('prudent',.26,1),('open',.95,0),('sign',10.,0)]:
            score=scale*(scalar if key=='sign'else error)-rank
            strict=np.all(x.valid[:,held:],1)
            ix=order(score[:,held:],K-held)
            candidate=source.copy();candidate[:,held:]=take(source[:,held:],ix)
            candidate[~strict]=source[~strict]
            candidates[name+'__'+key]=candidate
    return candidates
def issue_rank(method):
    d=release(method)
    start=packets(d.q);r=response();l=ledger()
    meta={}
    for label,base in start.items():
        src=base[d.q];x=comparison(d,src,r,l)
        trials=policies(x,src);book={}
        for k,v in trials.items():
            eq(np.sort(v,1),np.sort(src,1));book[k]=sig(v)
        target=D/method/(label+'.npz')
        npz(target,q=d.q,**{k:v^src for k,v in trials.items()})
        meta[label]=dict(initial=sig(base),rules=book,forecasts=sha(target),coverage=x.valid.sum(0).tolist())
        log(label,len(trials),x.valid.sum(0))
    report(D/method/'seal.json',dict(script=sha(Path(__file__)),model=d.receipt,ledger=l.digest,slates=meta,
              preferences=sha(HERE/'preference_gate22.py'),pair=r.receipt,graph=method,
              original=sha(HERE/'extended_offer22.py'),evidence=sha(HERE/'extended_pairs22.py')))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('methods',nargs='+')
    for tag in a.parse_args().methods:issue_rank(tag)
