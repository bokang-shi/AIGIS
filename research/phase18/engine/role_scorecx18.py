"""Consume the independently committed task matching this PBS array position."""
from role_learn18 import EXPERIMENTS,SLOT
from role_evaluate18 import summarize,verified,J
if __name__=='__main__':
 assert 3<=SLOT<=len(EXPERIMENTS)
 label=EXPERIMENTS[SLOT-1]+'_93451'
 if (J/('role_metrics_'+label+'.json')).is_file():verified('role_metrics_'+label)
 else:summarize(label)
