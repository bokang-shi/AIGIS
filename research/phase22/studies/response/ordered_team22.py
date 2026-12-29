"""A matched six-arm, five-seed follow-up at constant dose weighting."""
from pathlib import Path
import os,sys
import field22 as learner
from threadpoolctl import threadpool_limits
SEEDS=[430211,503789,747401,791123,863617]
ARMS={
    'ordered':('aligned','inhibition',.35,.35,2.65),
    'moderate':('aligned','inhibition',.35,.35,1.),
    'orderedChemical':('none','inhibition',.35,.35,2.65),
    'orderedRelabel':('reassigned','inhibition',.35,.35,2.65),
    'orderedSilent':('aligned','inhibition',0.,0.,2.65),
    'orderedScramble':('aligned','shuffle',.35,.35,2.65)}
if __name__=='__main__':
    tag,seed,arm=sys.argv[1:]
    s=SEEDS[int(seed)-1];name=list(ARMS)[int(arm)-1]
    assert learner.sha(Path(learner.__file__))=='df51ecf07b76e68aaed8beb549c8cdad8086a32202270c616591eb3287f30f46'
    assert learner.ARMS['ordered']==ARMS['ordered'] and int(os.environ['THREADS'])==10
    learner.ARMS.update(ARMS)
    with threadpool_limits(1,user_api='blas'):
        learner.fit('amountA','frMapA',tag,name,s,18)
