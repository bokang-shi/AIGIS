"""Assemble all eligible late expressions without reading receiver outcomes."""
from pathlib import Path
import json
import numpy as np
from contract20 import durable,check,sha,need
import roster20

SOURCE='8dc4022cade4a00daefb8bb1951b5391bf50a820a2dbf95bdc3bdb608314e73f'
IDENTITY='cb122727977864c73d78c0812e3a78efac2c945cd05c8ab5121da224b76a750c'
ALIGN='b68c8c6ec2b732b24fba4af62a9159c3c781a96f14526304e8caef1c2e6dd0e9'


def pack(home):
    check(roster20.__file__,SOURCE)
    base=home.parents[1]
    source=base/'phase19_2026-12-26/independent/profiles'
    with np.load(check(source/'late_inputs.npz',roster20.PLATE))as f:
        q=f['q']
        fold=f['fold']
    with np.load(check(source/'identity.npz',IDENTITY))as f:
        clear=f['safe'][q]
        np.testing.assert_array_equal(f['fold'][q],fold)
    need(len(q)==18323 and clear.all() and np.all(np.diff(q)>0),'Incomplete late records')
    np.testing.assert_array_equal(np.setdiff1d(np.arange(18324),q),[15874])
    words,inputs=roster20.text(base,q)
    with np.load(check(home/'alignA/rows.npz',ALIGN))as f:subset=f['rows']
    np.testing.assert_array_equal(np.sort(subset),q[fold==0])
    sample=[home/'base54.smi',home/'additional112.smi']+sorted((home/'sampleA').glob('b??.smi'))
    archive=sum([f.read_text().splitlines() for f in sample],[])
    arr=np.asarray(words,dtype='U')
    np.testing.assert_array_equal(arr[np.searchsorted(q,subset)],archive)
    out=home/'clean_words_A'
    out.mkdir()
    with (out/'original.npz').open('xb')as f:
        np.savez_compressed(f,q=q,fold=fold,smiles=arr,clear=clear)
    bundle=sha(out/'original.npz')
    data=dict(rows=len(q),folds=np.bincount(fold).tolist(),source=SOURCE,loader=sha(__file__),
              primary=roster20.MOLECULE,align=ALIGN,input=roster20.PLATE,screen=IDENTITY,
              archives=inputs,compared=len(subset),labels=False,order_or_logits=False,packet=bundle)
    durable(out/'issued.json',data)
    return sha(out/'issued.json'),bundle,(out/'original.npz').stat().st_size

