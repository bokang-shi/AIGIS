"""Reconstruct the single overwritten receipt and validate it against the master ledger.

The original generator placed both the complete-network header and the
aggregate report in a file named complete.json. Forecast arrays and the
recorded digest of the header survived. Rebuild the header in isolation
with the original pinned source, then verify both digests before grading.
"""
import sys,json
from threadpoolctl import threadpool_limits
import combination22 as c
from price_read22 import run,PROGRAM
from risk22 import ROOT,sha,log,receipt

def restore(tag,first):
    assert sha(c.__file__)==PROGRAM
    master=ROOT/first/'complete.json'
    r=json.loads(master.read_bytes())
    assert r['program']==PROGRAM and r['previous']==c.SET
    assert r['modes']['complete']=='6d2f39875f70c6d9dd3b088d210de30726fa12d0c347ec05cce8bd65c81d7972'
    units=ROOT/(first+'_receipt')
    with threadpool_limits(limits=1):
        h=c.historical()
        name,stamp=c.apply(tag,units,c.historic_signs(),(h,*c.base_orders(h)),c.SET,'complete')
    same=sha(ROOT/first/'complete.npz')==sha(units/'complete.npz')
    log('CHECK',same,stamp,r['modes'][name])
    assert same
    assert stamp==r['modes'][name]
    receipt(units/'restored.json',dict(master=sha(master),raw_card=stamp,
        restored_with=sha(__file__),forecasts=sha(units/'complete.npz'),reconstruction='identical'))
if __name__=='__main__':
    tag,files,output=sys.argv[1:]
    restore(tag,files.split(',')[0])
    run(tag,files,output)
