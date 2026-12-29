"""One completed development dataset while the other array finishes. No refit or selection."""
import tab_compare18 as comp
from paths18 import *
assert not LOCAL and SCOPE=='publication'
assert all((J/f'cross_tab_bindingdb_{s}_{i}.json').exists()for s in comp.SEEDS for i in (0,1))
comp.replay.history=comp.collect
comp.replay.verify_score()
results,sources=comp.replay.run('bindingdb',True)
files=[]
for i,k in enumerate(('summary','allocations','subgroups','cells','contrasts')):
 f=F/'crossed/context_binding'/(k+'.tsv')
 assert not f.exists()
 table(f,results[i]);files.append(f)
done('cold_tab_binding',files,inputs=sources,source=sha(Path(__file__)),core=sha(comp.ROOT/'comparison18.py'),
     transport=sha(comp.ROOT/'transport_compare18.py'),dataset='bindingdb',final=sha(Path(comp.__file__)))
