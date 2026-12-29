"""Read verified paired forecasts for semi-synthetic promotion trials."""
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import admit20 as c

REGISTRY='c24522615d4a438fb1f4252cec664f040f516cbb6e46eadf029cd65be02015e1'
MASK='6ae2a48591a29a450499942969d08aa4745e823b07be155b3ee6ae12ebe0ca5a'
MERIT='a2ca50b115be2ae85f9f1192a1c6c6dcadf73931cb03bb77c5b412db37b5bb51'
DUAL='36660eb5bc5d8fd0a7584ce8089bb105f83ba491cc98e1aa3071fa444f2ccb10'
DEEP=('direct','consensus','relocated','protein','scrambled','panel','exposure','conditional')
OUTER=(
 'e8ccc43365b0d5a70da27e35941be5029f164e6d718689d65ce630ba9568a881',
 '4dcefa0c9d1784735d1a40926c41c83cc276d223b6b2b3e676f5e02626db8d3e',
 'eed363818a0e77b7cb30c40ea5be0261a1d030e45faad76760d9fb0dc6c3c7d6',
 '843c2ce17c16c3cf7cfe80b0c76f5e3fe2d20d38da9b1065be1c5028ee732b61')
FILES=('admit20.py','insert_inputs20.py','insert_priors.json','insert_register20.py','insert_value20.py','INSERT_PLAN.md')
def meta():
    return c.note(c.HERE/'insert_priors.json',REGISTRY)
def read(x,q,k,g):
    name=f'fold{k}_recv{g}'
    h=meta()['panels'][name]
    assert h['omitted']==sorted({k,g})
    z=c.read(c.pin(c.LOCAL/'receiver'/(name+'.npz'),h['sha']),'q','ids','ten','slot','entry','priority')
    expected=q[x['fold'][q]==g]
    c.eq(z['q'],expected)
    assert z['ids'].shape==(len(expected),72)and np.isin(z['ids'][z['ids']>=0],x['eligible']).all()
    admitted=np.argsort(-np.where(z['ids']>=0,z['entry'],-1e8),kind='stable')[:,:10]
    order=np.argsort(-np.take_along_axis(z['priority'],admitted,1),kind='stable')
    c.eq(np.take_along_axis(admitted,order,1),z['slot'])
    c.eq(np.take_along_axis(z['ids'],z['slot'],1),z['ten'])
    return z
def proposals(eligible,q):
    root=c.STORE/'broad_A'
    h=c.note(root/'packet.json',MASK)
    assert not h['labels_opened']and not h['labels']
    data=c.read(c.pin(root/'mask.npz',h['positions']),'eligible','top','q')
    c.eq(data['eligible'],eligible);c.eq(data['q'],q)
    assert c.sig(data['top'])==h['top'] and data['top'].shape==(len(q),128,3)
    return data['top']
def role_scores(k,g,expected,eligible,fold):
    if k==g:
        root=c.STORE/'dual_fit_A'/f'fold{k}.json'
        h=c.note(root,OUTER[k]);s=h['setup']
        assert s['input']==DUAL and s['role']==k and not s['held_labels']
        z=c.read(c.pin(root.with_suffix('.npz'),h['packet']))
        c.eq(z['q'],expected)
        index=np.arange(len(expected));stamp=OUTER[k]
    else:
        import insert_nested20 as previous
        a,b=sorted((k,g))
        root=c.XX/'results/joint/second_roles'/previous.REL/previous.JOB/f'double_{a}{b}.json'
        stamp=previous.PINS[str(a)+str(b)]
        h=c.note(root,stamp)
        assert h['cache']==DUAL and not h['observations_in_output']
        z=c.read(c.pin(root.with_suffix('.npz'),h['packet']))
        assert all(c.sig(v)==h['keys'][n]for n,v in z.items())
        assert np.all(np.diff(z['q'])>0)and set(np.unique(z['fold']))=={a,b}
        c.eq(z['fold'],fold[z['q']])
        index=np.flatnonzero(z['fold']==g)
        c.eq(z['q'][index],expected)
    c.eq(z['eligible'],eligible)
    names=list(z['names'])
    scores=z['raw'][index][:,:,[names.index(m)for m in DEEP]]
    assert scores.shape==(len(expected),c.S,len(DEEP))and np.isfinite(scores).all()
    return np.ascontiguousarray(scores),stamp
def live_input(q,eligible):
    root=(c.XX/'workstation/admission' if c.REMOTE else c.STORE)/'merit_A'
    h=c.note(root/'registered.json',MERIT)
    x=c.read(c.pin(root/'registered.npz',h['scores']))
    c.eq(x['q'],q);c.eq(x['eligible'],eligible)
    c.eq(x['incumbent'],c.anchor()['registered_dominance'][q])
    return x
def slate(x,q,k,g,top,*,actual=False,base=None):
    if actual:
        assert k==g
        data=live_input(q,x['eligible'])
        target=q[x['fold'][q]==g]
        req=np.searchsorted(q,target)
        offer=dict(ids=data['ids'][req],entry=data['entry'][req],priority=data['utility'][req],
                   ten=data['incumbent'][req],q=target)
    else:
        offer=read(x,q,k,g)
        req=np.searchsorted(q,offer['q'])
    c.eq(q[req],offer['q'])
    val,stamp=role_scores(k,g,offer['q'],x['eligible'],x['fold'])if base is None else base
    return NS(ids=offer['ids'],entry=offer['entry'].astype('f'),priority=offer['priority'].astype('f'),
              ten=offer['ten'],q=offer['q'],deep=val,top=top[req],stamp=stamp)
