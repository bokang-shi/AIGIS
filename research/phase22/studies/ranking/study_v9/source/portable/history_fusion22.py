"""Conditional assay pooling using legacy and historical sign logits."""
import numpy as np
from scipy.special import expit,logit
def pool(graph,reply,prior,adapted,responded,survey,volume,repeated):
    # Inputs may be raggedly packed across molecules. One set of sign
    # values per requested target. All support decisions are historical.
    subject=tuple(np.asarray(v,'f8')for v in (graph,reply,prior,adapted,responded,survey))
    if any(v.shape!=subject[0].shape or not np.isfinite(v).all() for v in subject):
        raise ValueError('Matched finite inputs required')
    g,r,p,a,z,x=subject
    dense=np.asarray(volume,bool)
    contest=np.asarray(repeated,bool)
    if dense.shape!=g.shape or contest.shape!=g.shape:raise ValueError('Support shape')
    h=(g+.5*dense*(r-g)).astype('f').astype('f8')
    confident=(g+.5*contest*(r-g)).astype('f').astype('f8')
    legacy=.5*p+.25*a+.25*z
    support=expit(x+1.)
    score=dict(history=h,prior=p,response=z,adapted=a,legacy=legacy,unconditional=.5*(g+r),
              graph=g,paired=r,contested=confident)
    score['mean']=.5*(h+p)
    score['overlap']=.5*(h+legacy)
    score['probability']=logit((.5*(expit(h)+expit(p))).clip(1.e-9,1.-1.e-9))
    score['odds']=.33*h+.67*p
    score['historical']=.67*h+.33*p
    score['response_mean']=.5*z+.5*h
    score['agreement']=.5*(p+confident)
    # The supervised model estimates survey propensity on independent,
    # earlier role data. Where it is low, the graph is a fallback.
    blend=.30+.40*support
    score['supported']=blend*p+(1.-blend)*h
    score['guarded']=(1.-blend)*p+blend*h
    score['supported_legacy']=blend*legacy+(1.-blend)*h
    score['separate']=np.where(dense,.50*(h+p),.5*g+.25*(a+z))
    score['disjoint']=np.where(dense,.60*h+.40*p,g)
    score['stronghold']=np.where(dense,p,g)
    score['override']=np.where(dense,h,p)
    score['three']=np.median(np.stack([g,r,p]),axis=0)
    score['liquidity']=.3*p+.2*legacy+.5*np.where(dense,.6*r+.4*g,g)
    return score
def scales(slots,x):
    r=np.asarray(slots,'f8')
    if (r<1).any()or(r>11).any():raise ValueError('Positions 1 to 10 and a single off-list symbol required')
    leader=(r==1).astype('f8')
    posterior=expit(x)
    rr=np.where(r<=10,1./r,0.)
    return dict(only=x,primary=leader+.96*posterior,
                extend=np.where(r<=10,12.-r,posterior),
                reciprocal=x+2.1*rr,first=x+3.75*leader,
                position=.7*leader+1.05*rr+posterior,
                list=x+3.5*rr+1.35*leader,
                modest=.55*leader+.36*rr+posterior,
                vote=leader+posterior+.22*rr)
