"""Opt-in supporter vote for one original-axis library at a time.

The existing lead and body stay available. Each legal chemistry contributes at
most one independent vote and no recipient receives its own alias. No model,
registration, benchmark identifier, document or response is read here.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
import library_graph19 as chemistry
import outside_lead19 as outside

SOURCES={
 'library_graph19':'05d4fb1281ac6a1591f293f7376c02e85dcb65b2e8c8e95feb6d2f1ca23185de',
 'outside_lead19':'e6a0defd2bac94611d4fb3696984c26d9c2d1604a253087f38070e044de2be31'}
def checked():
    result={}
    for module in (chemistry,outside):
        name=Path(module.__file__).stem
        value=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if value!=SOURCES[name]:raise ValueError('Unverified component source '+name)
        result[name]=value
    return result
def history(distance,clear):
    """True where all historical ligand similarities are below one half."""
    if not isinstance(distance,np.ndarray)or clear.dtype!=bool or clear.ndim!=1:
        raise ValueError('Expected historical similarity and clearance arrays')
    if distance.shape==(len(clear),4):
        v=distance.max(axis=1)
    elif distance.shape==clear.shape:v=distance
    else:raise ValueError('Invalid distance shape')
    if not np.isfinite(distance).all()or distance.min()<0 or distance.max()>1:
        raise ValueError('Expected finite Tanimoto similarity between zero and one')
    return clear&(v<.50)
def votes(component,original,independent,diagnostics=False):
    # Count eligible independent proposals in this chemistry component after
    # removing exactly one contribution for the querying molecule or alias.
    if component is None:
        zero=np.zeros(original.shape,'i4')
        return SimpleNamespace(listed=zero,first=zero,active=zero.astype(bool),bonus=zero.astype('f8'),
                               support=np.zeros(len(original),'i4'))
    local,_=outside.lookup(component,original)
    role=independent[component.owner]
    n=np.maximum(local[0]-(original[:,:,None]==role[:,None,:]).any(2),0)
    first=np.maximum(local[1]-(original==role[:,:1]),0)
    size=np.where(component.support,component.local[:,0]-1,0)
    legal=component.support[:,None]&(n>=3)&(n>=.10*size[:,None])
    if np.any(first>n):raise ValueError('Counts are inconsistent')
    bonus=np.where(legal,outside.value(first,n),0.)
    if diagnostics:
        np.testing.assert_array_equal(bonus,outside.fields(component,original,independent,diagnostics=True)['inside'])
    return SimpleNamespace(listed=n,first=first,active=legal,bonus=bonus,support=size)
def menu(original,lift,valid,distant):
    current=outside.decide(original,lift.bonus)
    np.testing.assert_array_equal(current[~valid],original[~valid])
    orders={'component':current}
    if distant is not None:
        if distant.shape!=valid.shape or distant.dtype!=bool:
            raise ValueError('Use a boolean clearance and distance mask')
        gated=np.where((valid&distant)[:,None],current,original)
        orders['component_protected']=gated
    return orders
def apply(original,independent,packed,raw,neutral,clear,*,distant=None):
    """Return alternative rankings. No in-place mutation.

    original and independent are the prior Joint lead_body and the Independent
    average_ordering lists in legacy target IDs. The caller supplies a complete
    library, using separate calls for distinct folds or unrelated submissions.
    Use distance < .5 AND historical clearance as the optional distant mask.
    """
    size=len(original)
    if size<1 or packed.shape!=(size,5,256)or packed.dtype!=np.uint8:raise ValueError('Invalid chemistry packet')
    for x in (original,independent):outside.assert_order(x,size)
    for k in (raw,neutral):
        if k.shape!=(size,)or k.dtype.kind not in 'US'or np.any(np.char.str_len(k)!=14):
            raise ValueError('Invalid connectivity key')
        if not np.isin(k.astype('S14').copy().view('u1'),np.arange(65,91)).all():
            raise ValueError('Malformed connectivity key')
    if clear.dtype!=bool or clear.shape!=(size,):raise ValueError('A clearance per molecule is required')
    space=outside.neighbours(packed,raw.astype('S14'),neutral.astype('S14'),clear,minimum=.40)
    component=outside.regions(space,.40)
    source=outside.campaign(space,independent,component)
    lift=votes(source,original,independent)
    orders=menu(original,lift,space.valid,distant)
    return SimpleNamespace(orders=orders,eligible=space.valid,speakers=len(space.rep),
                           changing=(orders['component']!=original).any(1),evidence=lift)
def compose(output,packet,average_ordering,*,identity=None,strings=None,distant=None):
    """Pass the result of reconciled19.infer and its upstream activation packet."""
    if identity is None:
        if strings is None:raise ValueError('Supply molecules or a checked pair of connectivity vectors')
        identity=chemistry.keys(strings,packet.fp)
    prior=output.orders['lead_body']
    if len(prior)!=len(packet.fp)or packet.blocked.dtype!=bool:raise ValueError('Invalid upstream roster')
    x=apply(prior,average_ordering,packet.fp,*identity,~packet.blocked,distant=distant)
    if not np.array_equal(x.eligible,output.eligible)or x.speakers!=output.speakers:
        raise ValueError('Alias roster differs from prior Joint stage')
    return x
