"""Exercise the adapter contract with deterministic, isolated synthetic evidence."""
from types import SimpleNamespace as Box
import numpy as np
if __package__:
    from . import stability_live20 as audit
else:
    import stability_live20 as audit


def check():
    rng=np.random.default_rng(811691)
    bits=rng.integers(256,size=(18,5,256),dtype='u1')
    ids=np.arange(len(bits)).astype('S16')
    first=np.tile(np.arange(10,dtype='i2'),(len(bits),1))
    active=np.ones(len(ids),bool)
    active[1]=False
    packet=Box(fp=bits,primary=first,blocked=~active,strings=list(map(str,range(len(ids)))),
               raw={'value':np.arange(len(bits))},native=first,distant=active)
    result=Box(eligible=active,representatives=int(active.sum()),order=first)
    state=Box(mode='frozen',fold=None,ok=np.ones(2117,bool))
    orders={'fixed':first}
    def prepare(client,query,menu):
        assert menu is orders and query is packet and client is engine
        return query,menu,result.representatives
    def keys(strings,fp):
        rows=np.asarray(strings,dtype=int)
        np.testing.assert_array_equal(fp,bits[rows])
        return ids[rows],ids[rows]
    operations=[]
    def offer(fp,mask,*,role):
        assert fp is bits and role=='mean'
        selected=np.flatnonzero(mask)
        return Box(eligible=np.arange(2117),names=['fixed'],positions=selected,use=mask,
                   raw=np.broadcast_to(selected[:,None,None],(len(selected),2117,1)))
    def infer(client,q,inputs,*,role,controls,search):
        raw,neutral=client.legacy.service.dual.base.keys(q.strings,q.fp)
        assert client.forest is engine.forest
        assert role=='mean' and not controls and search is None
        assert not q.blocked.any()
        packet2=client.gallery.offer(q.fp,~q.blocked,role=role)
        np.testing.assert_array_equal(packet2.raw[:,0,0],q.raw['value'])
        np.testing.assert_array_equal(packet2.positions,np.arange(len(q.fp)))
        np.testing.assert_array_equal(raw,q.raw['value'].astype(raw.dtype))
        np.testing.assert_array_equal(inputs['fixed'],q.primary)
        changed=q.primary.copy()
        changed[q.raw['value']==0,:2]=[1,0]
        operations.append(len(raw))
        return Box(orders={'pure':changed},eligible=~q.blocked)
    engine=Box(forest=object(),legacy=Box(service=Box(dual=Box(base=Box(keys=keys)))),
               gallery=Box(offer=offer))
    app=Box(role='mean',engine=engine,session=state,search=None)
    z=audit.check(Box(prepare=prepare,strategy=Box(infer=infer)),app,packet,orders,result)
    assert len(operations)==10 and sum(operations)==136
    assert z.messages[0]['leader_changes']==8 and z.messages[1]['status']=='blocked'
    assert all(v['status']=='unchanged' for v in z.messages[2:])
    return sum(operations)


if __name__=='__main__':
    print('Replayed',check())
