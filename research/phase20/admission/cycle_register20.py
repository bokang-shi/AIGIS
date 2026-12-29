"""Count exact-margin opportunities without opening development outcomes."""
import sys,os,numpy as np
from concurrent.futures import ThreadPoolExecutor
import cycle_source20 as frame
from cycle_source20 import source,c,HOME,CACHE,REGIMES
FILES=frame.FILES+('cycle_register20.py',)
def check(context,tag):
    b,prior=frame.roles(context,tag)
    m=frame.collapse(b)
    movable=frame.core(m)
    a=frame.statistics(m);b0=frame.statistics(movable)
    if not frame.movable(movable.q,movable.t,movable.y).all():raise ArithmeticError('not saturated')
    start=413557+REGIMES.index(tag)*598
    changed,stats=frame.swap(movable.q,movable.t,movable.y,start,rounds=2)
    if stats['delta']<16:raise ArithmeticError('insufficient response exchange')
    c.log('CYCLE DATA',tag,a['measured'],b0['measured'],b0['queries'],b0['receptors'],
              b0['positive'],b0['dyads'],stats['delta'])
    return tag,dict(source=b.report,raw=m.report,all=a,movable=b0,perm=stats,seed=start)
def run():
    receipt=HOME/'cohorts.json'
    if receipt.exists():raise FileExistsError(receipt)
    test=frame.fixture();context=source.setup()
    c.log('CYCLE FIXTURE',test)
    with ThreadPoolExecutor(max_workers=c.THREADS)as group:
        results=dict(group.map(lambda t:check(context,t),REGIMES))
    stamp=c.save(receipt,dict(check=test,tags=REGIMES,exam=results,upstream=frame.PIN,
                  code=c.code(FILES),outcomes=False))
    c.log('CYCLE ROSTERS',stamp)
if __name__=='__main__':
    with c.threadpool_limits(1):run()
