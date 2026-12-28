"""Optional later confirmation and explicit fallback for a supplied earlier library.

No data files, training examples, bank identifiers, query indices or response
fields are used. The earlier calculation requires its own original forecasts.
"""
from types import SimpleNamespace as Box
import numpy as np
import dual_library19 as dual
import paired_voter19 as pair

def ten(x,n,ok):
    x=np.asarray(x)
    if x.shape!=(n,10)or x.dtype.kind not in 'iu'or np.any(x<0)or np.any(x>=len(ok)):
        raise ValueError('Invalid ten')
    if not ok[x].all()or (np.diff(np.sort(x,axis=1),axis=1)==0).any():
        raise ValueError('Ineligible or repeated target')
    return x

def earlier(current,clear,ok,*,chemistry=None,arbitrate=None):
    """Absent chemistry keeps the Independent answer.

    If supplied, chemistry must be an already grouped, alias-safe earlier
    proposal. The arbitration callable returns a rank permutation per row.
    With no callable, return the chemistry-only version on clear molecules.
    """
    n=len(current);clear=np.asarray(clear)
    if clear.shape!=(n,)or clear.dtype!=np.bool_:
        raise ValueError('Missing earlier clearance')
    base=ten(current,n,ok)
    if chemistry is None:
        if arbitrate is not None:raise ValueError('Arbitration requires earlier chemistry')
        return base.copy()
    new=ten(chemistry,n,ok)
    if arbitrate is not None:
        pos=np.asarray(arbitrate(new))
        if pos.shape!=new.shape or pos.dtype.kind not in 'iu'or not np.all(np.sort(pos)==np.arange(10)):
            raise ValueError('Invalid earlier arbitration permutation')
        new=np.take_along_axis(new,pos,axis=1)
    return np.where(clear[:,None],new,base)

def confirm(packet,z,second,protected,ok,ballots):
    """Add complementary vote choices given the two-admission protected order."""
    n=len(protected);current=ten(protected,n,ok)
    np.testing.assert_array_equal(second['primary'][z.clear],z.updated[z.clear])
    np.testing.assert_array_equal(current[~z.clear],z.prior[~z.clear])
    if not ballots:return {}
    votes={}
    for key,x in ballots.items():
        if key in ('matched','all','close','control'):raise ValueError('Reserved name')
        v=ten(x,n,ok)
        np.testing.assert_array_equal(v[packet.blocked],z.prior[packet.blocked])
        votes[key]=np.where(z.clear[:,None],v,z.updated)
    field=dual.base.depth.panel(second,packet.fp,z.a,z.b,z.clear,current,packet.native,
                               packet.raw['conditional'],extra=votes)
    out={}
    for key,v in votes.items():
        chosen=pair.decisions(z.updated,v,current,field,key,z.clear)['corroborated']
        np.testing.assert_array_equal(chosen[~z.clear],current[~z.clear])
        np.testing.assert_array_equal(np.sort(chosen),np.sort(current))
        out[key]=chosen
    return out

def infer(forest,strings,packet,*,average_ordering,skeleton,distant,paired_distant=None,identity=None):
    """Later bank only. If paired_distant is absent keep protected_three."""
    ok=forest.app.ok
    if identity is None:identity=dual.base.keys(strings,packet.fp)
    z=dual.metadata(packet,identity,distant,average_ordering,skeleton,ok)
    def stage(x):
        return dual.base.partition.base.issue(forest,packet.fp,z.a,z.b,x,packet.native,packet.raw,z.clear)
    first,second=stage(z.prior),stage(z.updated)
    issued=dual.combine(packet,z,first,second,ok)
    current=issued.orders['protected_three']
    extra={}if paired_distant is None else {'paired':paired_distant}
    variants=confirm(packet,z,second,current,ok,extra)
    return Box(orders=issued.orders,confirmed=variants.get('paired',current).copy(),
               paired_available=bool(variants),eligible=z.clear.copy(),speakers=issued.speakers)
