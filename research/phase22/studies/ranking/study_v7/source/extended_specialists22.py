"""Blind address list for exact matched selectivity on the same 6,853 pairs.

The labels determine which pairs are measurable. Model-facing addresses
are canonicalized by target order independently of polarity. Only the
reader reconstructs which side is active. The weights and the offer panels
are fixed before these addresses are prepared.
"""
from molecular_attribution22 import *
from extended_offer22 import HOME
import torch
from portable.signed_tail22 import Response
SCOPE=HOME/'specialists'
def opportunities(h):
    previous=graph('no_bitset',19)
    ids,_=panel(previous)
    q=previous.q
    pairs=receptor_masks(h,q,ids)
    assert len(pairs.row)==6853 and len(np.unique(pairs.query))==4719
    left=np.minimum(pairs.active,pairs.negative);right=np.maximum(pairs.active,pairs.negative)
    address=np.column_stack((pairs.query,left,right)).astype('i4')
    keys=np.lexsort((address[:,2],address[:,1],address[:,0]))
    sorted_=address[keys]
    assert len(np.unique(sorted_,axis=0))==len(sorted_)and (left<right).all()
    return NS(address=sorted_,pairs=pairs,index=keys,q=q,ids=ids)
def freeze():
    address=opportunities(Audit()).address
    path=SCOPE/'questions.npz'
    npz(path,address=address)
    report(path.with_suffix('.json'),dict(queries=4719,pairs=6853,selection=INDEP,labels=BANK,
              code=sha(Path(__file__)),payload=sha(path)))
    log('sealed measurement panel',sig(address))
@torch.inference_mode()
def forecast():
    torch.set_num_threads(3)
    x=SCOPE/'questions.json';spec=file(x);check(HERE/'extended_specialists22.py',spec['code'])
    all_=read(check(x.with_suffix('.npz'),spec['payload']))['address']
    fp=read(check(DEV,PACK),'packed')['packed']
    axis=roster()['eligible']
    col=np.searchsorted(axis,all_[:,1:])
    eq(axis[col],all_[:,1:]);eq(fp.shape,(N,5,256))
    manifest=OUT/'portable/tail_weights.json'
    outputs={};notes={}
    for name,digest in file(manifest).items():
        f=check(OUT/name,digest)
        k=f.parent.name
        card=file(f.parent/'run.json')
        assert card['input']['omit']is None and card['input']['identities']==52614
        assert card['exposure']==sha(OUT/'identity/eligibility.json')
        assert card['files'][f.name]==digest
        pack=torch.load(f,map_location='cpu',weights_only=False)
        eq(pack['eligible'],axis)
        net=Response(**pack['spec']['architecture'])
        net.load_state_dict(pack['state'],strict=True)
        net.eval()
        receptor=net.receptors(pack['protein'])
        fields=[]
        for begin in range(0,len(all_),512):
            ix=slice(begin,begin+512);q=all_[ix,0]
            z=net.molecules(torch.as_tensor(fp[q]))
            i,j=torch.as_tensor(col[ix]).T
            trial=net.pair(z,receptor[i],receptor[j])
            counter=net.pair(z,receptor[j],receptor[i])
            torch.testing.assert_close(trial[:,:3],-counter[:,:3],atol=1.e-5,rtol=0.)
            direction=pack['history'][i,j].float()*pack['spec']['prior']
            reflected=pack['history'][j,i].float()*pack['spec']['prior']
            torch.testing.assert_close(direction,-reflected,atol=1.e-5,rtol=0.)
            fields.append(torch.stack([trial[:,0]+direction,trial[:,0],trial[:,1],trial[:,2],direction],1).numpy())
        output=np.concatenate(fields)
        assert np.isfinite(output).all()
        notes[k]=dict(source=sha(f.parent/'run.json'),file=digest,output=sig(output))
        log('graded inputs',k,output.shape)
        outputs[k]=output
        del net,pack
    assert set(outputs)=={'full','aligned','therapy','strict'}
    marker=SCOPE/'replies.npz'
    npz(marker,**outputs)
    report(marker.with_suffix('.json'),dict(code=sha(Path(__file__)),model=sha(HERE/'portable/signed_tail22.py'),
           weights=sha(manifest),methods=notes,questions=sha(x),blocks=sha(marker),source=PACK,
           columns=['preference','residual','sign','potency','prior']))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','forecast'])
    k=p.parse_args().action
    if k=='freeze':freeze()
    else:forecast()
