"""Outcome-free reuse of frozen pair-specialist unary sign and potency heads.

The storage union has separate slices for the earlier role-omitted nominations,
the two frozen source models, issued orders and all evaluation addresses.
The calibrated learners later query only their own role's safe nominations.
Each scalar is a function only of one ligand, one receptor and fitted weights.
"""
from extended_window22 import *
from extended_offer22 import packets,release
from portable.signed_tail22 import Response
from bridge_graph22 import layout
import torch
def requests():
    x=questions();d=layout()
    eq(x.q,d.q);eq(x.axis,d.axis)
    def encode(ids):
        assert np.isin(ids,x.axis).all()
        return (x.q[:,None]*P+ids).ravel()
    controls=[x.keys,x.q[d.row]*P+d.axis[d.col]]
    sources=dict(address=x.doc,native=d.source,orders={})
    for key,old in packets(x.q).items():
        controls.append(encode(old[x.q]))
        sources['orders'][key]=sig(old)
    for key in ('common','chemical'):
        src=release(key);eq(src.q,x.q)
        controls.append(encode(src.offers[src.lead][:,:24]))
        sources[key]=src.receipt
    u=np.unique(np.concatenate(controls))
    x.respond=u;x.column=np.searchsorted(x.axis,u%P);x.rowall=u//P
    eq(x.rowall*P+x.axis[x.column],u)
    x.sources=sources
    return x
def released():
    p=TESTS/'response.json';m=file(p)
    check(HERE/'extended_response22.py',m['source']);check(HERE/'portable/signed_tail22.py',m['module'])
    check(TESTS/'keys.json',m['inputs']['address'])
    assert m['signature']==sha(OUT/'portable/tail_weights.json')
    data=read(check(p.with_suffix('.npz'),m['file']))
    u=data.pop('keys')
    assert sig(u)==m['keys'] and np.all(np.diff(u)>0)
    for k,v in data.items():assert sig(v)==m['models'][k]['values']
    return NS(keys=u,values=data,receipt=sha(p),meta=m)
def retrieve(d,q,t,required=True):
    address=q[:,None].astype('i8')*P+t
    j=np.searchsorted(d.keys,address).clip(max=len(d.keys)-1)
    valid=(t>=0)&(t<P)&(d.keys[j]==address)
    if required:assert np.all(valid|(t<0)|(t>=P))
    return {k:np.where(valid[:,:,None],v[j],0.).astype('f')for k,v in d.values.items()},valid
@torch.inference_mode()
def run():
    guard()
    torch.set_num_threads(4)
    x=requests();z=x.respond
    log('respond',len(z),len(x.keys),sig(z))
    manifest=OUT/'portable/tail_weights.json'
    f=read(check(DEV,PACK),'packed')['packed']
    assert f.dtype==np.uint8 and f.shape==(N,5,256)
    details={};values={}
    for rel,checksum in file(manifest).items():
        path=check(OUT/rel,checksum)
        doc=file(path.parent/'run.json')
        assert doc['files'][path.name]==checksum and doc['input']['identities']==52614 and doc['input']['omit'] is None
        assert doc['exposure']==sha(OUT/'identity/eligibility.json')
        key=path.parent.name
        pack=torch.load(path,map_location='cpu',weights_only=False)
        eq(pack['eligible'],x.axis)
        net=Response(**pack['spec']['architecture']);net.load_state_dict(pack['state'],strict=True)
        net.eval();table=net.receptors(pack['protein'])
        batch=torch.cat([net.molecules(torch.as_tensor(f[t:t+1024]))for t in range(0,len(f),1024)])
        forecasts=np.empty((len(z),2),'f2')
        for t in range(0,len(z),8192):
            sl=slice(t,t+8192)
            who=torch.as_tensor(x.rowall[sl],dtype=torch.long);target=torch.as_tensor(x.column[sl],dtype=torch.long)
            code,output=net.outcome(batch[who],table[target])
            if not t:
                pair=net.pair(batch[who],table[target],table[target.roll(1)])
                torch.testing.assert_close(pair[:,3],output[:,0],rtol=0.,atol=1.e-6)
            forecasts[sl]=output.numpy()
        assert np.isfinite(forecasts).all()
        details[key]=dict(values=sig(forecasts),weights=checksum,run=sha(path.parent/'run.json'))
        values[key]=forecasts
        log('scored',key,forecasts.shape,forecasts.min(),forecasts.max())
        del batch,net,pack
    assert set(details)=={'full','aligned','strict','therapy'}
    target=TESTS/'response.npz';npz(target,keys=z,**values)
    report(target.with_suffix('.json'),dict(source=sha(Path(__file__)),module=sha(HERE/'portable/signed_tail22.py'),
           inputs=x.sources,signature=sha(manifest),models=details,columns=['sign','potency'],keys=sig(z),
           file=sha(target),molecules=PACK,torch=torch.__version__,device='cpu'))
    log(sha(target),target.stat().st_size)
if __name__=='__main__':run()
