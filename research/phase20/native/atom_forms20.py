"""Post-issue, label-free comparison of representation changes by view."""
from pathlib import Path
import argparse
import json
import os
import numpy as np
from contract20 import check,sha,need,durable
from raw_both20 import EARLY,LATE,WORDS,PRIOR

LATER='7ecaa5ba131c9701b6067ae297c62b9d1ce6720f874f6000047421f12c1f3b18'
EARLIER='e9792b6a0bf496880d3b60713ca945acb5bd00f3b95ca232be33d728770dd840'
VERSIONS=['r2','feat','path','pairs','torsion']


def counts(old,issued,groups):
    n=len(old)
    need(old.shape==issued.shape==(n,5,256) and old.dtype==issued.dtype==np.uint8,'Different packed schemas')
    change=old^issued
    rows=(change!=0).any(axis=2)
    active=rows.any(axis=1)
    out=dict(total=n,cases=int(active.sum()),groups=np.bincount(groups[active],minlength=4).tolist(),
             by_view=rows.sum(axis=0).tolist(),bytes=(change!=0).sum(axis=(0,2)).tolist(),
             bits=np.unpackbits(change,axis=-1).sum(axis=(0,2)).tolist())
    return active,out


def run(early,later):
    base=Path(os.environ['XX'])
    root=base/'results/native'
    out=root/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']
    out.mkdir(parents=True,exist_ok=False)
    old=Path(os.environ['XIX'])/'inputs/independent/profiles'
    reads=dict(early=(root/EARLY,EARLIER),late=(base/'results/joint'/LATE,LATER))
    a=json.loads(check(reads['early'][0]/'summary.json',early).read_text())
    answer={}
    records={}
    for clock,(folders,pin)in reads.items():
        with np.load(check(old/(clock+'_inputs.npz'),pin))as src:
            q,fold,fp=[src[k]for k in ['q','fold','fp']]
        if clock=='early':
            with np.load(check(Path(os.environ['XVIII'])/'inputs/fixed/prior_earlier.npz',PRIOR))as src:
                ix=np.flatnonzero(src['clean'])
                np.testing.assert_array_equal(q,ix+18324)
                np.testing.assert_array_equal(fold,src['fold'][ix])
                np.testing.assert_array_equal(fp,src['fp'][ix])
        else:
            with np.load(check(base/'inputs/native/clean_words_A/original.npz',WORDS))as src:
                np.testing.assert_array_equal(q,src['q'])
                np.testing.assert_array_equal(fold,src['fold'])
                need(src['clear'].all(),'Ineligible historical row')
        issued=np.empty_like(fp)
        need(len(fold)==len(q)==len(fp) and set(fold)==set(range(4)),'Unexpected group roles')
        for role in range(4):
            index=fold==role
            card=(a['blocks'][str(role)] if clock=='early' else
                  json.loads(check(folders/f'{role}.json',later[role]).read_text())['answer'])
            with np.load(check(folders/f'{role}.npz',card['packet']))as f:
                np.testing.assert_array_equal(q[index],f['q'])
                np.testing.assert_array_equal(fold[index],f['fold'])
                need(f['clear'].all(),'Unexpected withheld position')
                issued[index]=f['fp']
        mask,answer[clock]=counts(fp,issued,fold)
        if clock=='late':
            records.update(q=q[mask],fold=fold[mask],archived=fp[mask],issued=issued[mask])
    with (out/'changed.npz').open('xb')as fd:
        np.savez_compressed(fd,**records)
    summary=dict(views=VERSIONS,inputs=[EARLIER,LATER],smiles=[PRIOR,WORDS],forecasts=[early,later],
                 alterations=answer,source=sha(__file__),labels=0,private=sha(out/'changed.npz'))
    durable(out/'summary.json',summary)
    print('Ordered features verified',answer,sha(out/'summary.json'))


if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('earlier')
    cmd.add_argument('later',nargs=4)
    args=cmd.parse_args()
    run(args.earlier,args.later)

