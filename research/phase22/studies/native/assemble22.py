"""Restore the serialized molecular packets and vote once at full library size."""
from pathlib import Path
from types import SimpleNamespace
import sys,os,time,json
import numpy as np
import historical22 as h
from io22 import sha,load,note,save,provenance,OUT,log
ROWS='b68c8c6ec2b732b24fba4af62a9159c3c781a96f14526304e8caef1c2e6dd0e9'
SOURCE='33a66c506398776e'

def join(parts):
    v=parts[0]
    if isinstance(v,dict):
        assert all(x.keys()==v.keys() for x in parts)
        return {k:join([x[k]for x in parts])for k in v}
    if isinstance(v,tuple):
        assert all(len(x)==len(v)for x in parts)
        return tuple(join(t)for t in zip(*parts))
    assert isinstance(v,np.ndarray)and all(x.dtype==v.dtype for x in parts)
    return np.concatenate(parts)

def assemble(name):
    start=time.monotonic()
    panels=h.mount()
    src=h.BASE/'inputs/native'
    align=load(src/'alignA/rows.npz',ROWS,['rows','offsets'])
    n=len(align['rows'])
    assert n==4581 and 15874 not in align['rows'] and len(np.unique(align['rows']))==n
    from contract20 import read_request,check
    order=np.argsort(align['rows'])
    proof=[];pieces=[];names=None;strings=[];records=[]
    for i,block in enumerate(panels):
        path=h.FOLDER/f'{i}.json'
        r=json.loads(path.read_text())
        assert r['block']==block and r['serial']==i and not r['labels'] and not r['archive_decisions']
        assert r['source']==h.FAST and r['requests']==h.PLAN and r['release']==SOURCE
        assert block['count']==np.diff(align['offsets'])[i]
        assert r['code']['historical22.py']==sha(h.__file__)
        expected=load(path.with_suffix('.npz'),r['packet'])
        fields,orders=h.unpack(r['layout'],expected)
        folder=src/block['label']/'held'
        check(folder/'request.json',block['request'])
        prefix,meta=read_request(folder)
        assert meta['mode']=='held'and meta['fold']==0
        np.testing.assert_array_equal(fields['fp'],prefix['fp'])
        np.testing.assert_array_equal(expected['strings'],prefix['input_smiles'])
        local=tuple(expected['names'].tolist())
        if names is None:names=local
        assert local==names and len(names)==204 and len(orders)==59
        assert not fields['blocked'].any()
        strings.extend(expected['strings'].tolist())
        pieces.append((fields,orders))
        proof.append(dict(pin=sha(path),request=block['request'],seconds=r['seconds'],rows=block['count']))
    fields,orders=join(pieces)
    del pieces
    packet=SimpleNamespace(**fields,names=names,role=0,strings=strings)
    assert len(packet.fp)==n and len(strings)==n and packet.x.shape==(n,72,204)
    dest=OUT/name;dest.mkdir(exist_ok=True,parents=True)
    q=align['rows'][order]
    def gather(d,prefix):
        return {prefix+k:v[order]for k,v in d.items()}
    # Preserve the full Independent output even if the Joint operation fails.
    a=save(dest/'independent.npz',q=q,fp=packet.fp[order],native=packet.native[order],
          smiles=np.asarray(strings)[order],**gather(orders,'order__'))
    b=save(dest/'features.npz',q=q,native=packet.native[order],names=np.asarray(names),x=packet.x[order])
    first=note(dest/'independent.json',dict(**provenance(__file__),blocks=proof,axis=ROWS,packet=a,
            features=b,role=0,n=n,labels=False,historical_policy=True))
    log('INDEPENDENT',a,b,first)
    session=h.session()
    from serve20 import validate,OPERATION
    assert OPERATION['balanced']=='registered_dominance_admitted'
    validate(packet,orders,session.ok)
    tick=time.monotonic()
    # One library, in the same sequence as submitted. Do not repartition for
    # ranking. The roster permutation is applied only to the serialized return.
    z=session.joint(packet,orders)
    assert z.eligible.all() and z.available and len(z.orders)>=2
    assert all(o.shape==(n,10)and session.ok[o].all()and o.min()>=0 and
               (np.diff(np.sort(o,axis=1),axis=1)>0).all()for o in z.orders.values())
    assert len(z.independent)==n
    joint=save(dest/'joint.npz',q=q,original=z.independent[order],**gather(z.orders,'joint__'))
    log('JOINT',note(dest/'joint.json',dict(**provenance(__file__),parent=first,independent=a,joint=joint,
            targets=list(z.orders),role=0,order='input request sequence',n=n,eligible=int(z.eligible.sum()),
            speakers=int(z.speakers),admissions=int(z.admissions),activity_labels=False,
            seconds=time.monotonic()-start,joint_seconds=time.monotonic()-tick)))
if __name__=='__main__':assemble(*sys.argv[1:])
