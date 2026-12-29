"""Disambiguate two optional controls and recover only the four old layouts.

The repeated study calls a new prevalence-adjusted mixture "residual". An
earlier experiment already used this label for a direct residual correction.
Check BOTH against the two definitions before assessing any new layout.
"""
import repeat22 as orig
from repeat22 import z,c,os,sys,sha,signed,note,np,log
from pathlib import Path
FIRST=(10864,12478,12290,12110)
PUBLISHED='021641ad132b4a6c3eaf9e85f24e15c1e40afcbb39d6a613e7d52dc5e8803de4'
normal=orig.transmit
def distinguish(t,front,jump,prob,bucket,extended):
    for policy,score in normal(t,front,jump,prob,bucket,extended):
        if policy!='residual':
            yield policy,score
            continue
        yield 'prior_adjusted',score
        old=next(x for tag,x in z.menu(t,front,jump,prob,bucket,False) if tag=='residual')
        yield 'residual',old
def main(name):
    assert sha(orig.__file__)==PUBLISHED
    orig.transmit=distinguish
    slot=int(os.environ['SLOT'])
    assert slot in range(1,5)
    orig.work(name,slot)
    path=c.BASE/name/f'{slot}.json'
    m=signed(path,sha(path))
    assert sha(path.with_suffix('.npz'))==m['packet']
    with np.load(path.with_suffix('.npz'),allow_pickle=False)as f:
        amounts={k:int(np.sum(f['negative__'+k+'__prior_adjusted']!=f['negative__'+k+'__residual']))for k in ['treated','signal','origin']}
    log('REPLAY_DIFFERENCES',slot,amounts,'expected first',FIRST[slot-1])
    assert amounts['treated']==FIRST[slot-1]
    assert m['checks']>=36
    result=note(path.with_suffix('.control.json'),dict(code=sha(__file__),worker=PUBLISHED,source=sha(path),
         matches=m['checks'],assignment='residual to prior_adjusted for fresh layouts',differences=amounts))
    log('ACCEPTED',slot,result)
if __name__=='__main__':main(sys.argv[1])
