"""Original-axis Joint menus from molecular forecasts on one supplied library.

No query identifier, panel membership, evaluation response or forecast archive
is used. Preserve input IDs on the 2,117-eligible legacy axis. Earlier 46-slot
inputs belong to ballot_menu19.earlier and must be submitted separately.
"""
from types import SimpleNamespace as Box
import numpy as np
import dual_library19 as dual
from rejoin_service19 import confirm

def _space(packet,z):
    space=dual.speakers.candidate.outside.neighbours(packet.fp,z.a,z.b,~packet.blocked,minimum=.40)
    np.testing.assert_array_equal(space.valid,z.clear)
    np.testing.assert_array_equal(space.rep,z.representatives)
    return space,dual.speakers.candidate.outside.regions(space)

def _place(packet,z,admission,seed,axis,space):
    """Evaluate one of the two independent branches of dual_library19.combine."""
    shown=dual.base.partition.predict(admission,axis,rule='censored')
    np.testing.assert_array_equal(admission['primary'][z.clear],seed[z.clear])
    features=dual.base.depth.panel(admission,packet.fp,z.a,z.b,z.clear,shown,packet.native,
                packet.raw['conditional'],extra=dict(study=z.study,updated=z.updated,prior=z.prior))
    permission=dual.base.depth.permit(features,'study')|dual.base.depth.permit(features,'updated')
    remainder=dual.base.depth.advance(shown,permission)
    first=dual.base.depth.decision(shown,features,'prior','dense')[:,0]
    base=dual.base.replace_lead(remainder,first)
    order,_=dual.speakers.history(*space,base,z.updated,z.far)
    np.testing.assert_array_equal(np.sort(order),np.sort(shown))
    np.testing.assert_array_equal(order[~z.clear],z.prior[~z.clear])
    dual.base.ids(order,axis)
    return order

def _motion(packet,axis,z,tail,first,new,*,extra=None,available=True):
    """The head and tail differ in volunteer information. Both use the same molecules."""
    np.testing.assert_array_equal(z.clear,tail.clear)
    np.testing.assert_array_equal(z.representatives,tail.representatives)
    np.testing.assert_array_equal(first['partition'],new['partition'])
    view=_space(packet,z)
    initial=_place(packet,z,first,z.prior,axis,view)
    replacement=_place(packet,tail,new,tail.updated,axis,view)
    protected=dual.stitch(initial,replacement)
    variants={'previous_prefix':protected,'old_union':replacement}
    if extra is not None:
        np.testing.assert_array_equal(first['partition'],extra['partition'])
        original=_place(packet,z,extra,z.updated,axis,view)
        before=dual.stitch(initial,original)
        approved=confirm(packet,z,extra,before,axis,{'paired':tail.updated})['paired']if available else before
        variants.update(previous=before,corroborated=approved,confirmed_prefix=dual.stitch(approved,replacement))
    for k,v in variants.items():
        dual.base.ids(v,axis)
        np.testing.assert_array_equal(v[~z.clear],z.prior[~z.clear])
    np.testing.assert_array_equal(protected[:,:3],initial[:,:3])
    return Box(orders=variants,eligible=z.clear.copy(),speakers=len(z.representatives),
         available=available,independent=z.prior)

def infer(forest,strings,packet,*,average_ordering,skeleton,distant,paired_distant=None,identity=None,
          include_confirmed=False):
    """Return previous_prefix (two admissions), old_union, and optional controls.

    Require the original high ten as packet.primary. skeleton is the molecular
    anonymous historical update. paired_distant is its chemistry-protected
    paired alternative. If missing, previous_prefix is exactly the former
    protected-three list. include_confirmed=True adds a third admission only
    when the paired order is supplied. Distant means cleared and maximum
    original historical similarity strictly below .50.
    """
    ok=forest.app.ok
    if identity is None:identity=dual.base.keys(strings,packet.fp)
    def metadata(order):
        return dual.metadata(packet,identity,distant,average_ordering,order,ok)
    z=metadata(skeleton)
    tail=z if paired_distant is None else metadata(paired_distant)
    if np.any((tail.updated!=z.updated).any(1)&~z.far):raise ValueError('Changed non-distant paired input')
    def stage(seed):
        return dual.base.partition.base.issue(forest,packet.fp,z.a,z.b,seed,packet.native,packet.raw,z.clear)
    first=stage(z.prior)
    latest=stage(tail.updated)
    existing=(latest if np.array_equal(tail.updated,z.updated)else stage(z.updated))if include_confirmed else None
    result=_motion(packet,ok,z,tail,first,latest,extra=existing,available=paired_distant is not None)
    result.admissions=2+int(existing is not None and existing is not latest)
    return result
