"""Optional two-admission order. Requires one submitted library and three molecular forecasts."""
from types import SimpleNamespace as Box
import numpy as np
import reconciled19 as base
import speaker_tail19 as speakers

def stitch(earlier,later,depth=3):
    """Use a protected prefix in its original order, then the next distinct IDs."""
    if earlier.shape!=later.shape or earlier.ndim!=2 or earlier.shape[1]!=10 or not 0<depth<10:
        raise ValueError('Aligned ordered lists and a valid prefix length are required')
    top=earlier[:,:depth]
    duplicate=(later[:,:,None]==top[:,None,:]).any(2)
    pos=np.argsort(duplicate,axis=1,kind='stable')[:,:10-depth]
    return np.column_stack([top,np.take_along_axis(later,pos,1)])

def metadata(packet,identity,distant,study,updated,ok):
    n=len(packet.fp)
    if not n or packet.fp.shape!=(n,5,256)or packet.fp.dtype!=np.uint8:raise ValueError('Five packed views')
    if packet.blocked.shape!=(n,)or packet.blocked.dtype!=bool:raise ValueError('Alias veto')
    if distant.shape!=(n,)or distant.dtype!=bool or np.any(distant&packet.blocked):
        raise ValueError('Supply clear & max historical Tanimoto < .50')
    if ok.shape!=(2637,)or ok.dtype!=bool or ok.sum()!=2117:raise ValueError('Original eligible axis')
    if packet.native.shape!=(n,72):raise ValueError('Native receptor offers')
    base.ids(packet.native,ok)
    for k in base.KEYS:
        value=packet.raw[k]
        if value.shape!=packet.native.shape or not np.isfinite(value[packet.native>=0]).all():
            raise ValueError('Native '+k)
    a,b=(np.asarray(k)for k in identity)
    for v in (a,b):
        if v.shape!=(n,)or v.dtype.kind not in 'SU'or not np.all(np.char.str_len(v)==14):
            raise ValueError('Connectivity vectors')
    a=a.astype('S14');b=b.astype('S14')
    if not np.isin(np.column_stack((a,b)).copy().view('u1'),np.arange(65,91)).all():
        raise ValueError('Connectivity encoding')
    high=packet.primary
    for v in (high,study,updated):
        if v.shape!=(n,10)or v.dtype.kind not in 'ui'or v.min()<0:raise ValueError('Independent top tens')
        base.ids(v,ok)
        np.testing.assert_array_equal(v[packet.blocked],high[packet.blocked])
    _,clear,reps=base.canonical(a,b,packet.fp,~packet.blocked)
    return Box(a=a,b=b,clear=clear,representatives=reps,far=distant&clear,
        prior=high,study=np.where(clear[:,None],study,high),updated=np.where(clear[:,None],updated,high))

def combine(packet,z,first,second,ok):
    """Compose two six-partition issuances from exactly the same slot-level evidence."""
    for key in ('partition',):np.testing.assert_array_equal(first[key],second[key])
    space=speakers.candidate.outside.neighbours(packet.fp,z.a,z.b,~packet.blocked,minimum=.40)
    groups=speakers.candidate.outside.regions(space)
    np.testing.assert_array_equal(space.valid,z.clear)
    np.testing.assert_array_equal(space.rep,z.representatives)
    admissions=[];supports=[]
    for i,x in enumerate((first,second)):
        current=base.partition.predict(x,ok,rule='censored')
        seed=z.updated if i else z.prior
        np.testing.assert_array_equal(x['primary'][z.clear],seed[z.clear])
        field=base.depth.panel(x,packet.fp,z.a,z.b,z.clear,current,packet.native,
                        packet.raw['conditional'],extra=dict(study=z.study,updated=z.updated,prior=z.prior))
        select=base.depth.permit(field,'study')|base.depth.permit(field,'updated')
        body=base.depth.advance(current,select)
        leader=base.depth.decision(current,field,'prior','dense')[:,0]
        proposal=base.replace_lead(body,leader)
        order,detail=speakers.history(space,groups,proposal,z.updated,z.far)
        admissions.append(order)
        supports.append(x['support'].copy())
        np.testing.assert_array_equal(np.sort(order),np.sort(current))
    earlier,later=admissions
    both=stitch(earlier,later)
    answers={'prior_union':earlier,'old_union':later,'protected_three':both}
    for order in answers.values():
        base.ids(order,ok)
        np.testing.assert_array_equal(order[~z.clear],z.prior[~z.clear])
    return Box(orders=answers,eligible=z.clear.copy(),speakers=len(z.representatives),
               supported=np.stack(supports),independent=z.prior)

def infer(forest,strings,packet,*,average_ordering,skeleton,distant,identity=None):
    """Use high in packet.primary. Give single-library aligned scores from ActiveMode,
    StudyPolicy average_ordering and the anonymous skeleton admission+order path.
    """
    ok=forest.app.ok
    identity=base.keys(strings,packet.fp)if identity is None else identity
    z=metadata(packet,identity,distant,average_ordering,skeleton,ok)
    def make(x):
        return base.partition.base.issue(forest,packet.fp,z.a,z.b,x,packet.native,packet.raw,z.clear)
    return combine(packet,z,make(z.prior),make(z.updated),ok)
