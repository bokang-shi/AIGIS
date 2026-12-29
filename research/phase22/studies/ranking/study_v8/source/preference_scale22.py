"""Absolute selectivity scores conditioned on a separate retrieval forecast.

Every queried target can be scored independently on the same pre-issued
roster. Only the 'extend' controls also preserve the retrieval order as
a total ordering. Other scores serve as assay discriminants and should
not be interpreted as top-ten MAP without re-running catalogue competition.
"""
from preference_issue22 import *
from extended_offer22 import packets
from scipy.special import expit,logit
def recover(source):
    m=file(DEST/(source+'.json'))
    check(HERE/'preference_unary22.py',m['implementation'])
    check(HERE/'preference_issue22.py',m['creator'])
    check(HERE/'preference_gate22.py',m['pairs'])
    d=questions()
    assert m['address']==d.doc
    p=read(check(DEST/(source+'.npz'),m['packet']))
    assert sig(p['logit'])==m['score'];eq(d.keys,p['keys'])
    v={str(k):a.astype('f8')for k,a in zip(p['arms'],p['logit'].T)}
    return d,v,sha(DEST/(source+'.json'))
def rank_scale(slots,logit,valid):
    t=slots.astype('f8');first=(t==1.)
    rr=valid/t
    sign=expit(logit)
    # Unlisted receptors receive no vote or unsupported weak flag.
    # The corresponding positive-class confidence terms are continuous.
    return dict(extend=np.where(valid,12.-t,sign),
          position=rr+.005*sign,
          primary=first.astype('f8')+.96*sign,
          separate=1./np.maximum(t,1.)*valid+.45*sign,
          rank=rr+.90*sign,
          contrast=.53*rr+.70*sign,
          signed=.36*rr+.82*sign,
          marginal=logit+1.20*rr,
          exposure=logit+2.40*rr,
          combined=logit+1.75*rr+.75*valid,
          eligibility=logit+2.25*first+.25*valid,
          endorsement=logit+3.75*first,
          budget=logit+4.25*rr+1.35*first,
          probability=logit+2.25*np.log1p(4.*rr),
          survival=logit+1.20*valid,
          evidence=logit+1.85*first+.90*rr+.35*valid)
def candidates(q):
    p=packets(q)
    return dict(ind=p['ind'],joint=p['joint'],original_ind=starts()['ind'][:N],
               original_joint=starts()['joint'][:N])
def prepare(tag,original):
    d,x,ref=recover(original)
    tests=candidates(d.q)
    data={};traces={}
    for name,orders in tests.items():
        checkorder(orders,d.axis)
        present=orders[d.keys//P]==(d.keys%P)[:,None]
        valid=present.any(1);rank=np.where(valid,1+present.argmax(1),K+1)
        traces[name]=dict(parent=sig(orders),scores=sig(rank))
        key='ind'if name.endswith('ind')else 'joint'
        support={'graph':'common','response':'response_strict','mixture':'blend',
                 'molecular':'graph__common__chosen3'}
        if not name.startswith('original'):
            support.update(contest=key+'__common__chosen3',registry=key+'__common__double_chosen',
                           large=key+'__common__tested10')
        data[name+'__ranked']=1./rank
        for family,src in support.items():
            if src not in x:continue
            data[name+'__'+family+'__only']=x[src]
            formulas=rank_scale(rank,x[src],valid)
            for rule,value in formulas.items():
                data[name+'__'+family+'__'+rule]=value
    out=DEST/(tag+'.npz')
    record=np.column_stack(list(data.values())).astype('f')
    assert np.isfinite(record).all()
    npz(out,terms=record,keys=d.keys,rule=np.asarray(list(data)))
    report(out.with_suffix('.json'),dict(implementation=sha(Path(__file__)),history=ref,source=original,
          inputs=traces,control=sha(HERE/'extended_offer22.py'),outputs=sha(out),forecasts=sig(record),arms=len(data)))
    log(tag,record.shape)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('source')
    a=p.parse_args();prepare(a.tag,a.source)
