"""Resume only differing peer layouts after current-roster alignment."""
import os,sys
from pathlib import Path
import numpy as np
import join22 as worker
from io22 import sha,note,signed,load,log
from current22 import AUTH
ORIGINAL='ca6b21be4de3b8d659745dd79dfcb2a523bb79422d21e7c5d5f84e202ddb0e0c'
def run(k,series,unit):
    assert sha(worker.__file__)==ORIGINAL
    old=worker.OUT/'bJoinA'/str(k)
    dst=worker.OUT/unit/str(k);dst.mkdir(exist_ok=True,parents=True)
    root=worker.OUT/series/str(k)
    f=root/'verified.json';pin=sha(f);ref=signed(f,pin)
    assert ref['reference']==AUTH and ref['alignment']==sha(Path(__file__).with_name('current22.py'))
    first=worker.OUT/'bEdgesA'/str(k)
    original=signed(first/'verified.json',ref['revalidated'])
    assert ref['trained']==original['trained']
    for layout in worker.LAYOUTS:
        base=old/(layout+'.json')
        meta=ref['held'][layout]
        assert meta['strict_replay']
        if not base.exists()or meta['changed']:continue
        earlier=load(first/(layout+'.npz'),original['held'][layout]['packet'])
        latest=load(root/(layout+'.npz'),meta['packet'])
        assert set(earlier)==set(latest)
        for a in latest:np.testing.assert_array_equal(latest[a],earlier[a])
        card=sha(base);entry=signed(base,card)
        assert entry['worker']==ORIGINAL and entry['contacts']==ref['revalidated']
        assert entry['scope']==layout and entry['role']==k and not entry['labels']
        path=dst/(layout+'.npz')
        assert sha(base.with_suffix('.npz'))==entry['orders']
        if not path.exists():os.link(base.with_suffix('.npz'),path)
        assert sha(path)==entry['orders']
        entry.update(contacts=pin,earlier=card,reuse=sha(__file__))
        note(dst/(layout+'.json'),entry)
        log('EXACT',k,layout,card)
    worker.run(k,series,unit)
if __name__=='__main__':run(int(os.environ['SLOT'])-1,*sys.argv[1:])
