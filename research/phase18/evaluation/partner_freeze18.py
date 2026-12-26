"""Lock the historical partner admission options before family1 testing."""
from datetime import datetime,timezone
from partner_input18 import *
LOCK=H/'partner_selection.json'
PILOT=('opportunities','placement','utility','rankorder','rescale','profile','single')
MODULES=('partner_input18','partner_fit18','partner_export18','partner_service18','partner_rules18','partner_policy18',
     'partner_adapt18','partner_adapt_test18','partner_scale18','partner_profile_rank18','partner_consensus18',
     'partner_pack18','partner_utility18','partner_utility_test18','partner_probe18','partner_stack18','partner_read18',
     'partner_profile18','partner_emit18','rank_depth_probe18','rank_guard18')
def protocol():
 files={k+'.py':sm.sha(H/(k+'.py'))for k in MODULES}
 return dict(modules=files,exploration={k:sm.sha(OUT/'prot0'/(k+'.tsv'))for k in PILOT},
      discovery='prot0',transfer='family1',axis=sm.AXIS,guard=sm.GATE,
      disclosure='Models fit historical direct-donor co-assays only. Both development tasks previously seen under other policies. Top-ten decision selection on prot0. Family1 historical graph fit examined, partner task outcomes excluded from selection.',
      inputs={n:sm.sha(OUT/n/'ready.json')for n in SOURCES},
      anchors=[sm.sha(H/'depth_selection.json'),sm.sha(H/'corroborate_sources.json')],
      objectives=['mixed MAP@10 over all active targets','observed active and weak returns','same-study dual active retrieval',
         'held target only and direct only','residual without the dominant prot0 target P03951'],
      main=['exchange with coactive on corrected','keep with coactive on corrected',
        'extended with coactive on depth_four where available'],
      contrasts=['corresponding incoming ten','equal-position reporting, similarity, exposure and permuted-donor alternatives',
        'pointwise chemistry and article component uncertainty, equal-paper summaries'],
      others=['First prot0 screening rule on the truncated list and fixed multiview calibration.',
         'Two-transfer prefix protection applied to the pre-calibration historical receiver.'])
def freeze():
 if LOCK.exists():raise FileExistsError(LOCK)
 f=OUT/'family1'
 assert not any((f/k).exists()for k in ('single.tsv','projection','consensus.npz','base','extended'))
 data=protocol()
 data['utc']=datetime.now(timezone.utc).isoformat()
 data['available']=sorted(x.name for x in f.iterdir())
 sm.dump(LOCK,data)
 print(data['utc'],sm.sha(LOCK))
def audit():
 info=sm.load(LOCK)
 for k,v in protocol().items():assert info[k]==v,k
 assert 'single.tsv' not in info['available']
 return sm.sha(LOCK)
if __name__=='__main__':
 if not LOCK.exists():freeze()
 print('Audited',audit())
