"""Apply unchanged single-chemical probability controls before any receiver scoring."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import resource
import time
import numpy as np
import posterior_one20 as live
from posterior_one20 import pin

CLEAN='raw_clean/0bc87b42a3b8a94a/344655.pbs-8'
INPUT='e296372a90ddca031797eb800895bd14387d4ecf704e1969ae6e0bfe6f440157'
ENGINE='b43c01395c0644cb6aeb177353871250cf3a3e19f15b5ea817e5e149f9542cdd'
SIZES=(4581,4582,4580,4580)


def sha(path):
    with Path(path).open('rb')as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,data):
    with path.open('x')as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')


def output():
    base=Path(os.environ['XX'])/'results/native'/os.environ['UNIT']/os.environ['REL']/os.environ['PBS_JOBID']
    base.mkdir(parents=True,exist_ok=False)
    return base


def issue(pins):
    begin=time.monotonic()
    out=output()
    base=Path(os.environ['XX'])
    a=base/'results/joint'/CLEAN
    b=Path(os.environ['SCR'])/'joint'/CLEAN
    sources={}
    api=live.load()
    with np.load(pin(base/'inputs/native/clean_words_A/original.npz',INPUT))as f:
        address=f['q']
        fold=f['fold']
        assert f['clear'].all()
        np.testing.assert_array_equal(np.setdiff1d(np.arange(18324),address),[15874])
        assert np.all(np.diff(address)>0)and len(address)==18323
    target=None
    result={k:np.full((len(address),10),-1,'i2')for k in live.NAMES}
    methods=[k+'_'+arm for k in live.LISTS for arm in ['list','sign']]
    for k,digest in enumerate(pins):
        receipt=json.loads(pin(a/f'{k}.json',digest).read_text())
        assert (receipt['role']==k and receipt['stage']==live.RELEASE and
                receipt['script']==ENGINE and receipt['raw_words']==INPUT and
                receipt['targets']==2117 and receipt['rows']==SIZES[k]and
                not (receipt['labels']or receipt['readout']or receipt['legacy']))
        origin=receipt['forecast']
        mask=fold==k
        with np.load(pin(b/f'{k}.npz',origin['packet']))as f:
            np.testing.assert_array_equal(f['q'],address[mask])
            np.testing.assert_array_equal(f['fold'],fold[mask])
            assert f['clear'].all()
            if target is None:
                target=f['eligible']
            np.testing.assert_array_equal(target,f['eligible'])
            head={name:f[name]for name in methods}
            z=live.rank(api,target,head,tuple(f['names'].tolist()),f['posterior'])
        for name,value in z.items():
            assert value.shape==(SIZES[k],10)and np.all(np.diff(np.sort(value,axis=1),axis=1)>0)
            result[name][mask]=value
        del head,z
        sources[k]=dict(rows=SIZES[k],receipt=digest,dense=origin['packet'],earlier=receipt['answer']['packet'])
        print('Reissued',k,round(time.monotonic()-begin,2),flush=True)
    for z in result.values():
        assert np.isin(z,target).all()and z.min()>=0
    packet=out/'orders.npz'
    with packet.open('xb')as f:
        np.savez_compressed(f,q=address,fold=fold,eligible=target,**result)
    worker=sha(__file__)
    meta=dict(roles=sources,inputs=INPUT,engine=live.RELEASE,weights=live.MODEL,eligible=2117,
              alias_alerts=1,labels=False,fitted=False,sender=False,old_proposals=False,
              later=len(address),methods=live.NAMES,service=sha(live.__file__),worker=worker,
              plan=sha(Path(__file__).with_name('POSTERIOR_PLAN.md')),packet=sha(packet))
    save(out/'issued.json',meta)
    # Separate, label-free verification of the pre-vote molecular baseline.
    for k,src in sources.items():
        with np.load(pin(a/f'{k}.npz',src['earlier']))as f:
            np.testing.assert_array_equal(f['q'],address[fold==k])
            np.testing.assert_array_equal(f['eligible'],target)
            np.testing.assert_array_equal(f['joint__molecular'],result['protein'][fold==k])
    save(out/'summary.json',dict(issued=sha(out/'issued.json'),**meta,checked=len(address)*10,
                elapsed=time.monotonic()-begin,memory_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
    print('Issued all controls',sha(out/'summary.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('pins',nargs=4)
    issue(parser.parse_args().pins)

