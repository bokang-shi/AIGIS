"""Preserve a timestamped rule-selection record independently of later scores."""
from rank_depth_data18 import *
from datetime import datetime,timezone
FROZEN=H/'depth_selection.json'
MODULES=('rank_depth18','rank_depth_cues18','rank_depth_probe18','rank_depth_data18','rank_guard18',
         'rank_depth_extra18','rank_depth_extra_test18','rank_depth_screen18','rank_depth_profile18')
EXPLORATION=('depth_profile.tsv','depth_probe.tsv','depth_extra.tsv')
def registration():
 return dict(code={u+'.py':sha(H/(u+'.py'))for u in MODULES},
    exploratory_results={u:sha(DEST/u)for u in EXPLORATION},
    anchor=sha(H/'corroborate_sources.json'),wide=sha(H/'wide_audit_inputs.json'),
    discovery='prot0',transport='family1',
    source=sha(OLDER/'journal/wideblocked_prot0.json'),
    disclosed='Both development cohorts were previously assessed with other methods. Only the added placement rule was selected on prot0.',
    endpoints=['mixed MAP@10, conditional on any observed active','observed active and weak recoveries at 10',
               'same-paper dual recovery','unsupported-only MAP@10','equal-paper MAP@10'],
    primary=['depth_four versus corrected','depth_protected versus corrected'],
    supportive=['depth_selective','depth_confident','breadth','teacher','depth_block_only versus narrow'],
    controls=['depth_raw','depth_chance','depth_history','depth_votes'],
    compare=['First two transfer rankings plus first six protected rankings in the two training arms.',
      'Full Pfam and query blocked consensus versus same-bank chemistry and paper holdout with no receptor block.',
      'Post hoc contrasts are conditional on the immutable candidate bank, teacher, screens and decision rule.'])
def freeze():
 if FROZEN.exists():raise FileExistsError(FROZEN)
 assert not committed('family1')
 assert not list((OLDER/'journal').glob('wideeval_*.json'))
 report=registration()
 report['utc']=datetime.now(timezone.utc).isoformat()
 report['available']=[f.name for f in sorted((OLDER/'journal').glob('wide*.json'))]
 logjson(FROZEN,report)
 print(report['utc'],sha(FROZEN))
def audit():
 record=sm.load(FROZEN)
 for k,v in registration().items():assert record[k]==v,k
 assert 'wideblocked_family1.json'not in record['available']
 return sha(FROZEN)
if __name__=='__main__':
 if not FROZEN.exists():freeze()
 print('Audited',audit())
