"""Original catalogue Joint tiers with explicit single-molecule fallbacks."""
import numpy as np
from types import SimpleNamespace as NS
from library_graph19 import canonical,keys
from library_profile19 import KEYS
from signed_service19 import ids,verify
from lead_tail19 import replace_lead
import entrant_order19 as partition
import molecular_depth19 as depth

STUDIES=('average_full','average_ordering')
BASE=('counted','dense','signed','guarded','head_only')
EXTRA=('repeated','ordering','consensus','qualified','signed_study','lead_body','switch_head','study_guarded','agreement_guarded')
WEIGHT=np.asarray([.44,.20,.14,.12,.10],'f8')

def peak(fp,raw,neutral,safe,block=96):
    """Reproduce the historical 192-primary, 32-secondary peak on a fresh library."""
    n=len(fp)
    group,allowed,rep=canonical(raw,neutral,fp,safe)
    values=np.zeros(n,'f')
    if len(rep)<2:return values
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
    mass=bits[fp].sum(-1).astype('i4')
    radius=np.unpackbits(fp[:,0],axis=-1).astype('f')
    target=radius[rep].T.copy()
    subset=np.flatnonzero(allowed)
    for lo in range(0,len(subset),block):
        q=subset[lo:lo+block]
        inter=radius[q]@target
        m=inter/np.maximum(1.,mass[q,0,None]+mass[rep,0][None,:]-inter)
        shortlisted=np.argsort(-m,axis=1,kind='stable')[:,:192]
        # Resolve blended ties by canonical reference order. This order is
        # shared even if many references have the same primary similarity.
        shortlisted.sort(axis=1)
        j=rep[shortlisted]
        overlap=bits[fp[q,None,:,:]&fp[j]].sum(-1)
        s=(overlap/np.maximum(1,mass[q,None,:]+mass[j]-overlap)).astype('f')
        mix=np.einsum('ijk,k->ij',s,WEIGHT).astype('f')
        other=group[q,None]!=group[j]
        ix=np.argsort(-np.where(other,mix,-1),axis=1,kind='stable')[:,:32]
        okay=other&(s[:,:,0]>=.22)&(mix>=.30)
        values[q]=np.take_along_axis(np.where(okay,mix,0.),ix,axis=1).max(1)
    verify(np.all(values[~allowed]==0),'vetoed speaker')
    return values

def challenge(current,field):
    order={'counted':depth.decision(current,field),
           'dense':depth.decision(current,field,rule='dense'),
           'signed':depth.decision(current,field,rule='signed')}
    if 'average_ordering'not in field.votes:return order
    order['repeated']=depth.decision(current,field,'average_full')
    order['ordering']=depth.decision(current,field,'average_ordering')
    order['qualified']=depth.decision(current,field,'average_ordering',rule='dense')
    order['signed_study']=depth.decision(current,field,'average_ordering',rule='signed')
    # Require both study adjustments to support each move. Reuse positions
    # only in the ranker's native cross-target comparison space.
    passage=depth.permit(field,'average_ordering')&depth.permit(field,'average_full')
    order['consensus']=depth.advance(current,passage)
    order['lead_body']=replace_lead(order['ordering'],order['dense'][:,0])
    # Preserve the prior hedged leader unless both study speakers agree.
    first=np.where(order['ordering'][:,0]==order['repeated'][:,0],order['ordering'][:,0],order['dense'][:,0])
    order['switch_head']=replace_lead(order['ordering'],first)
    return order

def route(x,body,field,peak_score,optional):
    order=challenge(body,field)
    good=x['support']&(peak_score>=.50)
    direct=x['primary']
    order['guarded']=np.where(good[:,None],order['dense'],direct)
    order['head_only']=replace_lead(order['dense'],np.where(good|(order['dense']!=direct[:,:1]).all(1),
                                    order['dense'][:,0],direct[:,0]))
    if optional is not None:
        standalone=optional['average_ordering']
        order['study_guarded']=np.where(good[:,None],order['ordering'],standalone)
        order['agreement_guarded']=np.where(good[:,None],order['switch_head'],standalone)
    return order,good

def infer(forest,strings,packet,*,average_full=None,average_ordering=None,identity=None):
    """Use ActiveMode in packet.primary. Optional study orders are additional, row-local predictions."""
    n=len(strings);ok=forest.app.ok
    fp=packet.fp
    verify(n>0 and fp.shape==(n,5,256)and fp.dtype==np.uint8,'five packed views')
    verify(packet.blocked.shape==(n,)and packet.blocked.dtype==bool,'veto')
    verify(packet.native.shape==(n,72)and packet.primary.shape==(n,10),'molecular slots')
    ids(packet.native,ok);ids(packet.primary,ok)
    for k in KEYS:
        v=packet.raw[k]
        verify(v.shape==(n,72)and np.isfinite(v[packet.native>=0]).all(),'molecular '+k)
    a,b=keys(strings,fp)if identity is None else identity
    a,b=np.asarray(a),np.asarray(b)
    for k in (a,b):
        verify(k.shape==(n,)and k.dtype.kind in 'SU'and np.all(np.char.str_len(k)==14),'identity')
    a=a.astype('S14');b=b.astype('S14')
    verify(np.isin(np.column_stack((a,b)).copy().view('u1'),np.arange(65,91)).all(),'connectivity')
    _,allowed,rep=canonical(a,b,fp,~packet.blocked)
    all_=average_full is not None
    verify(all_==(average_ordering is not None),'supply both study orders or neither')
    extra=None
    if all_:
        extra=dict(average_full=average_full,average_ordering=average_ordering)
        for key,v in extra.items():
            ids(v,ok);verify(v.shape==(n,10)and v.min()>=0,'independent '+key)
            # Historical alias exclusions must agree. All new branches
            # fall back to the original safe molecular head on such rows.
            np.testing.assert_array_equal(v[packet.blocked],packet.primary[packet.blocked])
            extra[key]=np.where(allowed[:,None],v,packet.primary)
    x=partition.base.issue(forest,fp,a,b,packet.primary,packet.native,packet.raw,allowed)
    baseline=partition.predict(x,ok,rule='censored')
    field=depth.panel(x,fp,a,b,allowed,baseline,packet.native,packet.raw['conditional'],extra=extra)
    best=peak(fp,a,b,allowed)
    results,active=route(x,baseline,field,best,extra)
    verify(set(results)==set(BASE+(EXTRA if all_ else ())), 'unknown menu')
    blocked={'study_guarded','agreement_guarded'}
    raw={'guarded',*blocked}
    for k,y in results.items():
        ids(y,ok);verify(y.min()>=0 and y.shape==(n,10),'incomplete order')
        ref=extra['average_ordering']if k in blocked else packet.primary
        absent=~active if k in raw else~x['support']
        np.testing.assert_array_equal(y[absent],ref[absent],err_msg=k)
        np.testing.assert_array_equal(y[~allowed],packet.primary[~allowed],err_msg=k)
        keep=active if k in raw else np.ones(n,bool)
        np.testing.assert_array_equal(np.sort(y[keep]),np.sort(baseline[keep]),err_msg=k)
    return NS(orders=results,reference=baseline,independent=packet.primary,eligible=allowed,
              active=x['support'],guard=active,peak=best,speakers=len(rep),peers=field.h[:,1])
