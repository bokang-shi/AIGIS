"""A library wrapper over prepared Independent Prediction calls on original AIGIS.

Only the explicit supplied molecules can exchange evidence. A single caller
may mix repeated representations. Exact copies never add votes. If a molecule
overlaps prior chemistry its entire alias component falls back to Independent.
"""
from types import SimpleNamespace as Box
import hashlib
import numpy as np
from library_graph19 import keys,search,canonical
from library_profile19 import KEYS
from library_policies19 import Forest,VARIANTS
from signed_service19 import verify,ids

def proposals(forest,strings,fp,native,primary,raw,blocked,*,policies=VARIANTS,identity=None):
    n=len(fp)
    verify(n>0 and n==len(native)==len(primary)==len(blocked),'Inconsistent molecule count')
    verify(fp.shape==(n,5,256) and fp.dtype==np.uint8,'Expected five original chemistry views')
    verify(native.shape==(n,72) and primary.shape==(n,10) and (primary>=0).all(),'Missing forecasts')
    verify(blocked.dtype==bool and blocked.ndim==1,'Missing eligibility')
    for k in KEYS:verify(raw[k].shape==native.shape and np.isfinite(raw[k]).all(),'Missing '+k)
    ids(native,forest.app.ok);ids(primary,forest.app.ok)
    if identity is None:
        identity=keys(strings,fp)
    a,b=identity
    verify(a.shape==b.shape==(n,),'Incorrect chemistry identities')
    # Canonical order removes roundoff dependence on the input row order
    # of sparse floating-point message sums. A chemical component supplies
    # exactly one sender, chosen without reference to any receptor score.
    fingerprint=np.asarray([hashlib.sha256(x).hexdigest().encode()for x in fp],'S64')
    j=np.lexsort((b,a,fingerprint))
    inv=np.argsort(j)
    group,eligible,representatives=canonical(a[j],b[j],fp[j],~blocked[j])
    graph=search(fp[j],a[j],b[j],~blocked[j])
    verify(not (graph.trust[~eligible]>0).any(),'Prior identity participated')
    ballot=forest.predict(graph,primary[j],native[j],{k:raw[k][j]for k in KEYS},policies)
    results={k:v[inv]for k,v in ballot.items()}
    for k,o in results.items():
        ids(o,forest.app.ok)
        verify(np.array_equal(o[~eligible[inv]],primary[~eligible[inv]]),'Invalid fallback')
    return Box(orders=results,independent=primary,degree=graph.actual[inv],
               trust=graph.trust[inv],similarity=graph.nearest[inv],eligible=eligible[inv],
               representatives=len(representatives),covered=int(eligible.sum()),
               components=len(np.unique(group)))
def merge(blocks):
    count=sum(len(part.fp)for part in blocks)
    verify(count>0,'Empty experiment')
    return Box(**{k:np.concatenate([getattr(part,k)for part in blocks])
                 for k in ('fp','native','primary','blocked')},
               raw={k:np.concatenate([part.raw[k]for part in blocks])for k in KEYS})
def submit(forest,strings,packet,policies=VARIANTS):
    return proposals(forest,strings,packet.fp,packet.native,packet.primary,packet.raw,
                     packet.blocked,policies=policies)
def probe(forest,strings,packet,result=None):
    n=len(strings)
    if result is None:result=submit(forest,strings,packet)
    def again(ix):
        block=Box(**{k:getattr(packet,k)[ix]for k in ('fp','native','primary','blocked')},
                  raw={k:packet.raw[k][ix]for k in KEYS})
        return submit(forest,[strings[k]for k in ix],block)
    out={}
    for key,ix in [('reverse',np.arange(n)[::-1]),('duplicate',np.r_[np.arange(n)[::-1],np.arange(min(8,n))])]:
        replay=again(ix)
        for name,v in result.orders.items():np.testing.assert_array_equal(replay.orders[name],v[ix])
        out[key]=dict(positions=len(ix)*10*len(result.orders),components=replay.components)
        np.testing.assert_array_equal(replay.degree,result.degree[ix])
        np.testing.assert_allclose(replay.trust,result.trust[ix],rtol=0.,atol=2.e-6)
    for ix in ([0],[0,0],[n-1,n-1,n-1]):
        replay=again(ix)
        verify(not np.any(replay.degree),'Isolated collection sent a message')
        for v in replay.orders.values():np.testing.assert_array_equal(v,packet.primary[ix])
    out['singleton']=6*10*len(result.orders)
    return out
