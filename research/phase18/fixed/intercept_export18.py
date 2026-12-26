"""Preserve independently reconstructed experimental ten-slot forecasts."""
from intercept_membership18 import *
KEYS=tuple(role+'__'+suffix for role in ('balance__native_new_sign','all__native_new_sign',
    'balance__role_new_sign','anchor__native_new_sign')for suffix in ('slots','tail'))
ARCHIVE=STORE/'admission_selected.npz'
def selection():
 methods=REPORT/'intercept_membership_pooled.tsv'
 receipt=REPORT/'intercept_membership.json'
 card=json.loads(receipt.read_text());assert card['files'][methods.name]==sha(methods)
 assert card['source']==sha(HERE/'intercept_membership18.py')
 with methods.open(encoding='utf8')as f:targets={r['name']:r for r in csv.DictReader(f,delimiter='\t')}
 m,ref,maps,actions=sealed()
 selected={k:actions[k]for k in KEYS}
 selected.update({k:ref[k]for k in ('observed__enter','observed__balanced','observed__screen')})
 for key in KEYS:np.testing.assert_array_equal(selected[key][~m['safe']],ref[BASE][~m['safe']])
 for old in ('observed__balanced','observed__screen'):
  assert np.count_nonzero(selected[old][~m['safe']]!=ref[BASE][~m['safe']])==2
 for name,pin in BENCH_HASH.items():assert sha(BANK/name)==pin
 a=bank();p=bank(True)
 for k in ('orig','rank_review','n','groups','fold'):np.testing.assert_array_equal(a[k],p[k][:N])
 selected.update(review=a['rank_review'],adapt_views=a['orig'])
 proof=[];full={}
 for key,v in selected.items():
  validate(v,a['ok']);assert v.shape==(N,10)
  combined=pooled_later(p,v)
  if key in KEYS:
   assert digest(combined)==targets[key]['order_digest']
   if key.endswith('__tail'):np.testing.assert_array_equal(v[:,:5],ref[BASE][:,:5])
  if key=='review':np.testing.assert_array_equal(combined,p['rank_review'])
  full[key]=combined
 baseline=full[BASE]
 ap=independence(p,full,baseline)
 for key,combined in full.items():
  recorded=ap[key][p['n']>0].mean();scores=metrics(p,combined)
  if key in KEYS:
   target=targets[key]
   assert abs(recorded-float(target['map10']))<1.e-12
   for field in ('hit1','recall10'):
    assert abs(scores[field][p['n']>0].mean()-float(target[field]))<1.e-12
   for field in ('active','weak'):assert int(scores[field].sum())==int(target[field])
  proof.append(dict(key=key,map10=recorded,hit1=scores['hit1'][p['n']>0].mean(),
    recall10=scores['recall10'][p['n']>0].mean(),active=scores['active'].sum(),weak=scores['weak'].sum(),
    changed=int((combined!=baseline).any(1).sum()),later=digest(selected[key]),pooled=digest(combined)))
 payload=dict(q=a['q'],fold=a['fold'],groups=a['groups'],safe=m['safe'],eligible=a['ok'],**selected)
 if ARCHIVE.exists():
  existing=read(ARCHIVE);assert set(existing)==set(payload)
  for k,v in payload.items():np.testing.assert_array_equal(v,existing[k])
 else:compressed(ARCHIVE,**payload)
 audit=table('intercept_export',proof)
 done('intercept_export',[ARCHIVE,audit],records=len(proof),queries=N,positions=10,keys=list(selected),
   metadata=['q','fold','groups','safe','eligible'],membership=sha(receipt),archive=OLD,source=sha(Path(__file__)),
   later_only=True,alias_rule='All new actions use observed__enter unchanged at the one excluded later identity. Original screen and balanced controls retain their own two distinct slots.',appended_reference=digest(p['orig'][N:]),reference=BENCH_HASH,
   address='Integer indices on original 2,637-coordinate axis with 2,117 eligible proteins.',
   scope='No labels. Development predictions only. For the original pooled scores, append the unmodified earlier 3,532 orders.')
 log(ARCHIVE.name,ARCHIVE.stat().st_size,sha(ARCHIVE),len(selected))
if __name__=='__main__':selection()
