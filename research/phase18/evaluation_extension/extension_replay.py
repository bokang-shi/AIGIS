"""Independently recompute the optional ballots using the release adapter."""
from simulate import *
from role_scores import read as forecast
from diversity_analysis import BASE
import library_extension as api
METHODS=('fixed_diverse','digest_mean','thin_diverse')
def regenerate(r):
    z=arrays(BASE/'geometry.npz')
    token=portable.tokens(r.slate.astype('<i2'),r.ids.astype('<i2'))
    rep,own=api.register(r.fp,r.raw,r.neutral,token)
    np.testing.assert_array_equal(rep,r.rep);np.testing.assert_array_equal(own,r.group)
    p,e=api.wide(r.fp,rep,own)
    assert np.array_equal(p,z['wide']),int((p!=z['wide']).sum())
    notice('wide entries',p.size)
    out={};diff={}
    for name in METHODS:
        if name=='digest_mean':continue
        q,f=api.select(r.fp,p,e,name)
        out[name]=(q,f)
    del p,e
    for key in api.SALTS:
        label='digest_'+str(key)
        q,f=api.partitions(r.fp,r.raw,r.neutral,token,rep,own,key,'cpu')
        A=z[label];A=np.take_along_axis(A,np.argsort(A<0,axis=1,kind='stable'),axis=1)
        if not np.array_equal(q,A):print(label,'peers',np.count_nonzero(q!=A))
        assert np.array_equal(q,A)
        out[label]=(q,f)
    for k,(q,f) in out.items():
        info=note(BASE/(k+'.json'))
        need=(dig(q)==info['peers'])
        if not need:print(k,'changed graph')
        assert need,k
        err=float(np.max(np.abs(edges(r,q)-f)))
        assert err<=2.e-7
        diff[k]=dict(entries=q.size,peer_sha=dig(q),maximum_edge_error=err)
    notice('portable networks next')
    return out,diff
def replay():
    r=data()
    p,stats=regenerate(r)
    ns=load_models(r)
    original=NS(orders={k:r.stable[k] for k in ['consensus','tail']},veto=~r.ok)
    original.orders['independent']=r.stable['reference']
    probes={};subdued={}
    for name,(q,e) in p.items():
        x=api.group(r.models,'cpu',r.known,r.stable['reference'],~r.ok,r.ids,r.x,r.prior,q,e)
        probes[name]=x
        m=note(BASE/(name+'.json'))
        for k in ('consensus','tail'):
            assert dig(x.orders[k])==m['summary'][k]['raw'],(name,k)
        notice('variant verified',name)
    expected=forecast(r)
    final=api.finish(original,r.known,probes,METHODS)
    counts={}
    for k in METHODS:
        for mode in ('consensus','tail'):
            key=k+'_'+mode
            y=final.orders[key]
            other=expected[k,mode,'preserve']
            assert np.array_equal(y,other)
            start=r.stable[mode]
            counts[key]=dict(entries=y.size,digest=dig(y),different_from_parent=(y!=start).any(1).sum(),
               locked_cells=(~r.known[start]).sum(),locked_changed=np.sum((y!=start)&~r.known[start]))
    write(BASE/'service_replay.json',dict(inputs=sha(BASE/'roles/predictions.json'),parent=sha(T/'replay.json'),
        n=N,device='cpu',source=sha(Path(__file__)),geometry=stats,decisions=counts,scope='after signed Independent Prediction',
        implementation={k:sha(HERE/k) for k in ['library_extension.py','joint_roles.py','chemical_ballot.py']}))
    notice('all decisions',sum(int(x['entries']) for x in counts.values()))
if __name__=='__main__':replay()
