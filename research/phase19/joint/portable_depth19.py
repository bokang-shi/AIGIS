"""Rank a calibrated forecast from one original-catalogue supplied library.

The packet must come from coherent_predict19.portable on the same identities.
All computations are independent of benchmark outcomes and source IDs.
"""
from types import SimpleNamespace as NS
import numpy as np
from signed_service19 import decide,ids,verify
from library_direct19 import slots
from library_profile19 import lookup,ranks
from library_policies19 import logits
from library_graph19 import canonical
from mode_joint19 import vote
from series_depth19 import terms,apply
from series_rate19 import sources,rerank
from series_near19 import side

def field_for(forest,fp,raw,neutral,primary,native,score,safe):
    """Canonicalize tied chemical inputs using a fingerprint of forecast data."""
    import hashlib
    from library_profile19 import KEYS
    from coherent_predict19 import portable
    # Keep each complete packet together. portable's second stable sort uses
    # packed chemistry and both connectivity keys. The forecast hash breaks
    # only exact structural ties and never joins unrelated molecules.
    pieces=[np.ascontiguousarray(x,dtype='<i4').view('u1')for x in (primary,native)]
    pieces.extend(np.ascontiguousarray(score[k],dtype='<f8').view('u1')for k in KEYS)
    data=np.column_stack(pieces)
    tie=np.array([hashlib.sha256(row).hexdigest().encode() for row in data],'S64')
    order=np.argsort(tie,kind='stable')
    inverse=np.argsort(order)
    forecast=portable(forest,fp[order],raw[order],neutral[order],primary[order],native[order],
                {k:score[k][order]for k in KEYS},safe[order])
    return {k:v[inverse]for k,v in forecast.items()}

def make(field,known,fp,raw,neutral,approved,kind='paired'):
    alias,safe,_=canonical(raw,neutral,fp,approved)
    c=field['candidates'];primary=field['primary']
    n=len(c)
    ids(primary,known);ids(c,known)
    verify(c.shape==(n,36)and primary.shape==(n,10)and np.array_equal(c[:,:10],primary),'calibrated roster')
    verify(field['eligible'].dtype==bool and field['eligible'].shape==(n,),'calibrated eligibility')
    enabled=safe&field['eligible']
    z=logits(field);entry,score=z['paired'];trade=z['trade'][0]
    if kind=='blend':entry=.5*(entry+trade)
    elif kind=='trade':entry=trade
    elif kind=='anchored':
        # Equivalent to the negative logarithm of a geometric mean rank.
        old=slots(primary,c)
        current=ranks(score,c>=0)
        score=-np.where(old<=10,.5*(np.log(old)+np.log(current)),np.log(current))
    elif kind!='paired':raise ValueError('unsupported admission')
    order=decide(c,entry,score,known)
    order[~enabled]=primary[~enabled]
    strength=lookup(c,order,score,0.)
    signs=lookup(c,order,field['measured'],0.)
    verify(np.isfinite(strength).all()and np.isfinite(signs).all(),'molecular evidence')
    use=np.repeat(enabled[:,None],10,axis=1)
    orders,_=vote(fp,alias,order,strength[:,0]-strength[:,1],signs[:,0]-signs[:,1],enabled)
    return NS(fp=fp,original=order,heads=orders,alias=alias,use=use,strength=strength,sign=signs,
              packed=c,entry=entry,score=score,clear=enabled)

def batch(v,head):
    first=v.heads[head]
    valid,active,sign=side(v.original,first,v.use,v.strength,v.sign)
    return NS(original=v.original,fp=v.fp,alias=v.alias,use=v.use,start=first,valid=valid,active=active,sign=sign)

def rank(v,head='near',policy='matched',signed=True):
    if policy=='unchanged':return v.heads[head].copy()
    x=batch(v,head)
    t=terms(x,10)
    return rerank(x,t,policy,signed=signed)

def comparative(v,checks=False):
    out=dict(solo=v.original,near=v.heads['near'],own=v.heads['own'],confirmed=v.heads['separated'])
    for head in ('near','own'):
        x=batch(v,head);t=terms(x,10);bank=sources(x,t)
        for k in ('local','matched','whole','agree'):
            for sign in (False,True):
                y=rerank(x,t,k,signed=sign,cached=bank)
                out[head+'_'+k+('_sign'if sign else '')]=y
        out[head+'_protect']=apply(x,t,'votes')
        out[head+'_position']=apply(x,t,'both')
        out[head+'_leader']=apply(x,t,'protected')
        if checks and head=='near':
            from series_rate_test19 import draws
            out.update(draws(x,t,bank,12))
    for y in out.values():
        np.testing.assert_array_equal(y[~v.use],v.original[~v.use])
        np.testing.assert_array_equal(np.sort(y),np.sort(v.original))
    return out
