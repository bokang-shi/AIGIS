"""Label-free receptor-channel intervention. Select before any derived features."""
from pathlib import Path
import numpy as np
from tail_score20 import RAW,HEAD,SIZE,demand,aligned,sig
PLAN=Path(__file__).with_name('KERNEL_ABLATION.md')
AXES=dict(retained='DPMUVA',direct='DDDDDD',annotated='DPPPPD',permuted='DMMMMD',
          assay='DAAAAA',aligned='DPPUUA',shuffled='DMMVVA')
COLUMN=dict(zip('DPMUVA',RAW))
assert RAW==('direct','protein','scrambled','consensus','relocated','panel')


def project(head,names,posterior,arm):
    allowed=tuple(COLUMN[a] for a in AXES[arm])
    demand(len(names)==len(set(names)) and set(allowed)<=set(names) and
          posterior.shape[1:]==(SIZE,len(names)),'Mismatched receptor scores')
    pared=posterior[...,[list(names).index(p)for p in allowed]]
    return aligned(head,RAW,pared)


def controls():
    rng=np.random.default_rng(847266)
    head={k:rng.normal(size=(2,SIZE)).astype('f')for k in HEAD}
    head[HEAD[-1]]=head[HEAD[-2]]
    x=rng.normal(size=(2,SIZE,len(RAW))).astype('f')
    result={}
    for arm,code in AXES.items():
        mask=[d not in code for d in 'DPMUVA']
        poisoned=x.copy()
        poisoned[:,:,mask]=np.nan
        z=project(head,RAW,poisoned,arm)
        np.testing.assert_array_equal(z,project(head,RAW,x,arm))
        np.testing.assert_array_equal(z,project(head,RAW[::-1],poisoned[:,:,::-1],arm))
        np.testing.assert_array_equal(z[...,:8],np.stack([head[k]for k in HEAD],axis=-1))
        if arm=='retained':np.testing.assert_array_equal(z,aligned(head,RAW,x))
        if arm=='direct':
            for i in range(6):np.testing.assert_array_equal(z[...,8+i],x[...,0].astype('f2').astype('f'))
        result[arm]=dict(code=code,restricted=int(sum(mask)),test=sig(z))
    return result
