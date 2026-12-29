"""Blinded extract of prior full-axis forecasts on the authorised later roster.

All archived weights and complete, immutable score tables predate this
request. Receptor addresses are indices only, never inputs to the fit.
"""
from condense22 import H,ORD,get,sha,sig,Path,np,os,json
PACK='b5e1e08c5644c21125402e85739d178590a2d63880206d7dc9493fce9c675aa1'
KEYS='8932cdf8959ec6d631919d26e0b041e67d763bb18f9d11604d0bbb2389c8a702'
def run():
    source=Path(os.environ['XX'])/'results/admission'
    base=Path(os.environ['XXII']);dst=base/'results/ranking/prior'/os.environ['UNIT']
    dst.mkdir(parents=True,exist_ok=True)
    original=get(source/'changes_A/ranked/orders.npz',ORD,'q','eligible')
    q=original['q'];axis=original['eligible']
    assert len(q)==18323 and 15874 not in q and len(axis)==2117
    keys=get(base/'inputs/ranking/unsigned.npz',PACK,'gaps')['gaps'].astype('i8').cumsum()
    assert len(keys)==31224 and sig(keys)==KEYS and np.all(np.diff(keys)>0)
    qr,tr=np.divmod(keys,2637)
    row=np.searchsorted(q,qr);col=np.searchsorted(axis,tr)
    np.testing.assert_array_equal(q[row],qr);np.testing.assert_array_equal(axis[col],tr)
    keep=np.zeros(len(keys),bool)
    x=np.zeros((len(keys),9,4),'f2');roles=np.full(len(q),-1,'i1')
    models=None
    for k,digest in enumerate(H):
        p=source/f'adapt_A/application/scores/fold{k}.json'
        assert sha(p)==digest
        info=json.loads(p.read_text())
        assert not info['labels_opened'] and info['heads']==['positive','survey','sign','rank']
        if models is None:models=info['arms']
        assert models==info['arms']
        z=get(p.with_suffix('.npz'),info['scores'],'eligible','q','logits')
        assert all(sig(v)==info['fields'][key]for key,v in z.items())
        np.testing.assert_array_equal(axis,z['eligible'])
        j=np.searchsorted(q,z['q']);np.testing.assert_array_equal(q[j],z['q'])
        assert np.all(roles[j]<0)
        roles[j]=k
        back=np.full(len(q),-1,'i4');back[j]=np.arange(len(j))
        mask=back[row]>=0
        assert not keep[mask].any()
        x[mask]=z['logits'][back[row[mask]],col[mask]]
        keep[mask]=True;del z
        print(k,int(mask.sum()),flush=True)
    assert keep.all()and (roles>=0).all()and np.isfinite(x).all()
    target=dst/'prior.npz'
    with target.with_suffix('.tmp').open('wb')as f:
        np.savez_compressed(f,keys=keys,arms=np.asarray(models),q=q,axis=axis,heads=np.asarray(info['heads']),values=x,fold=roles)
    target.with_suffix('.tmp').replace(target)
    note=dict(script=sha(Path(__file__)),archive=H,queries=PACK,bank=ORD,keys=KEYS,values=sig(x),
              output=sha(target),release=os.environ['REL'],job=os.environ['PBS_JOBID'])
    (dst/'prior.json').write_text(json.dumps(note,sort_keys=True,indent=1)+'\n')
    print(note,flush=True)
if __name__=='__main__':run()
