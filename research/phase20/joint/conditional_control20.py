"""Molecular and projected probability controls for one screened collection."""
from types import SimpleNamespace as Box
import numpy as np
from scipy.special import expit,softmax
import conditional_geometry20 as links

MODES=('alone','projection','similarity','unchanged_weight','signed','credible','equal','rotated','simple')
MAIN=('assigned','permuted','mix','biology','shuffled','direct','protein')
POST=('direct','protein','scrambled','consensus','relocated','panel')
PRIMARY='assigned'


def dist(x):
    y=x.sum(1,keepdims=True,dtype='f8')
    if not (np.all(y>0) and np.isfinite(y).all() and np.all(x>=0)):
        raise ValueError('Each target distribution requires positive mass')
    return (x/y).astype('f')


def propose(scores,k=10):
    if k<1 or k>scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError('Invalid probability table')
    order=np.empty((len(scores),k),'i2')
    for lo in range(0,len(scores),128):
        s=slice(lo,lo+128)
        order[s]=np.argsort(-scores[s],axis=1,kind='stable')[:,:k]
    return order


def direct(head,names=None,posterior=None):
    """Normalise within the supplied molecular prediction only."""
    base={key:softmax(head[key+'_list'].astype('f8'),axis=1).astype('f')
          for key in ('assigned','permuted','presence','reports')}
    for name in ('assigned','permuted','presence'):
        signal=head[name+'_sign']
        base['response_'+name]=dist(base['reports']*expit(signal))
    base['mix']=.5*(base['assigned']+base['response_assigned'])
    base['mix_null']=.5*(base['permuted']+base['response_permuted'])
    if posterior is not None:
        if len(posterior)!=len(base['assigned']) or posterior.shape[1:]!=(2117,len(names)):
            raise ValueError('Incompatible second posterior')
        for key in POST:
            base[key]=dist(expit(posterior[:,:,list(names).index(key)].astype('f')))
        base['biology']=.5*(base['assigned']+base['protein'])
        base['shuffled']=.5*(base['assigned']+base['scrambled'])
        base['separate']=.5*(base['assigned']+base['direct'])
        base['panel_mix']=.5*(base['mix']+base['consensus'])
        base['panel_control']=.5*(base['mix']+base['relocated'])
    return base


def project(x,d,choice):
    if choice not in MODES:
        raise ValueError('Unknown estimator')
    if choice=='alone':
        return x
    operators=d.matrices
    if choice=='simple':
        rank=propose(x)
        score=np.zeros_like(x)
        score[np.arange(len(x))[:,None],rank]=np.arange(1.,11.)**(-.80)
        return (score+3.*d.v.trust[:,None]*(operators['credible']@score)).astype('f')
    weight=d.p.share[:,None]
    key=choice
    if choice=='credible':
        weight=d.v.trust[:,None]
    elif choice=='similarity':
        key='direct'
    elif choice=='unchanged_weight':
        key='credible'
    message=operators[key]@x
    if choice=='signed':
        # Subtract redundant directions, with exactly the residual weight on
        # the observed molecule. Projection is never itself a measured sign.
        mass=d.p.signed.sum(1,keepdims=True)
        return dist(np.maximum(0.,x+weight*(message-mass*x)))
    return ((1.-weight)*x+weight*message).astype('f')


def factorial(head,base,context):
    """Separate exposure from signed evidence when applying molecular peer evidence."""
    original=base['reports']
    agreement=project(original,context,'projection')
    controls={}
    for mode in ('assigned','permuted','presence'):
        own=expit(head[mode+'_sign'])
        others=project(own,context,'projection')
        respondent=base['response_'+mode]
        controls['exposure_'+mode]=agreement*own
        controls['sign_'+mode]=original*others
        controls['joint_'+mode]=agreement*others
        controls['ordinary_'+mode]=project(respondent,context,'projection')
    return controls


def predict(head,names,posterior,fp,raw,neutral,axis,*,find,gram):
    b=direct(head,names,posterior)
    precursor=propose(b[PRIMARY])
    ctx=links.graph(fp,raw,neutral,precursor,find=find,gram=gram)
    orders={}
    for name,score in b.items():
        for mode in MODES if name in MAIN else ('alone','projection'):
            code=name+'__'+mode
            orders[code]=axis[propose(project(score,ctx,mode))]
        no_vote=~ctx.p.active
        if no_vote.any():
            np.testing.assert_array_equal(orders[name+'__alone'][no_vote],
                                          orders[name+'__projection'][no_vote])
    for key,value in factorial(head,b,ctx).items():
        orders[key+'__factor']=axis[propose(value)]
    evidence=np.column_stack((ctx.p.resolved,ctx.p.active,ctx.p.share,ctx.p.effective,
         ctx.p.coefficients.sum(1),np.maximum(0.,-ctx.p.coefficients).sum(1),ctx.v.peak,ctx.v.trust))
    return Box(orders=orders,evidence=evidence.astype('f'),owner=ctx.g.omit)
