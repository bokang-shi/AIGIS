"""Transfer C/P23 out-of-time pretraining heads to the complete original ranker.

The matched conditional-task and panel-trained treatments use the same
receiver, donor groups, sampling rows, label digest, and base predictor.
"""
from spatial_stack18 import *
from series_paths18 import SERIES
ROOT=SERIES/'original/heads/bridge'
MODES=('historical','distilled','combined','set_distilled','set_combined')
CODE={'series_bridge18.py':'9f28f9186dde5a5b7d8dc7c750ef730e332e63f8743f748cdfb7bf16e49b4554',
      'series_locations18.py':'50617d7fed44795dbed1aa2492182778b1fa1a2fd97f43b2362c4ab4dd58c399',
      'series_trees18.py':'52a8eb805657eaf6dded0228c10225ae3c91e0f0b2d2e5e3f8500cd113a3b8a5',
      'features.py':'fd6de69a6ac2c14814f1b20ab60e7b89b39977b215f0a909628db0214c338751',
      'bench.py':'084ac80a3008ba0eb52bc2713a9df103781d8bf9fa5330e1dded414aac395931'}
DEFAULT='aac6555922b53e7e34a1889aff83751e3cf8776d1857e1663ce91a76ed31ce18'
def proof(k,a,q):
 cards=[]
 for tag in ('calendar','calendar_set'):
  f=REMOTE/f'series_bridge_{tag}_{k}.json'
  content=json.loads(f.read_text());meta=content['configuration']
  assert content['signature']==hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
  assert meta['source']==CODE and meta['model_base']==DEFAULT and meta['model']=='original_only'
  assert meta['held_labels']==0 and meta['outer']==k and meta['test']==len(q)
  assert meta['grouping']==sha(BANK/'bank_later.npz')
  assert meta['sequence']==(tag=='calendar_set')
  assert all(v['outer']==k and v['exclusions']==sorted(set([k,v['receiver']]))for v in meta['native'])
  assert meta['held_groups']==digest(np.unique(a['groups'][q].astype('i8')))
  assert meta['donor_groups']==digest(np.unique(a['groups'][a['fold']!=k].astype('i8')))
  cards.append((content,sha(f)))
 left,right=[j[0]['configuration']for j in cards]
 assert {k for k in left if left[k]!=right[k]}=={'sequence','inputs'}
 for name,val in left['inputs'].items():assert right['inputs'][name]==val
 assert set(right['inputs'])-set(left['inputs'])=={'sequence_bare','sequence_panel'}
 return cards
def load_pair(k,a,z,q):
 cards=proof(k,a,q)
 raw={}
 for i,(info,pin)in enumerate(cards):
  name='calendar_set'if i else'calendar';f=ROOT/f'{name}_{k}.npz'
  assert sha(f)==info['files'][f.name]
  packet=read(f);np.testing.assert_array_equal(packet['q'],q)
  np.testing.assert_array_equal(packet['ids'],z['ids'][q]);assert tuple(packet['heads'])==JOBS
  if not i:raw.update(packet);raw['base']=raw.pop('native')
  else:
   np.testing.assert_array_equal(packet['native'],raw['base'])
   for s in ('combined','distilled'):raw['set_'+s]=packet[s]
 assert set(raw)=={'q','ids','heads','base',*MODES}
 for name in ('base',*MODES):assert raw[name].shape==(len(q),72,len(JOBS))and np.isfinite(raw[name]).all()
 return raw,[pin for _,pin in cards]
def run():
 assert ON_CX3
 t=time.time();fixed,original,pin=references()
 a,z,blind,archive,d=setup();primary=registration('spatial',a)
 choices={};proofs={};graded={name:np.zeros((N,72),'f')for name in ('base',*MODES)}
 for k in range(4):
  q=np.flatnonzero(a['fold']==k)
  spatial,first=verify_fold(primary,k,a,z,q);packet,second=load_pair(k,a,z,q)
  proofs[k]=[first,*second]
  e,pre,v=evidence_stage(q,k,z,a,archive,d)
  corr=agreement(spatial,'combined',primary['mask'][q],v['ids'])
  state,left,right=retained(v,archive[0][q],corr['agreement'])
  for arm in ('base',*MODES):
   graded[arm][q]=predict(packet,arm)['conditional']
   diff=agreement(packet,arm,np.ones(len(q),bool),v['ids'])
   for tag,order in route2(state,diff,left,right,e,pre):
    if arm=='base':
     np.testing.assert_array_equal(order,original['combined__ordering'][q]);continue
    name=arm+'__'+tag
    if name not in choices:choices[name]=np.empty((N,10),'i2')
    choices[name][q]=order
  log('calibrated chronological transfer',k,len(choices))
 orders=refine(a,choices,fixed,original)
 assert len(orders)==6*len(MODES)
 out=compressed(ROOT/'calendar_spatial_stack.npz',**orders)
 tests=[('historical','base'),('distilled','base'),('combined','base'),('set_distilled','distilled'),
        ('set_combined','combined'),('set_combined','base')]
 rows=evaluate(a,orders,fixed,original,dict(tests=tests))
 y=labels(a,z['ids']);i,j=np.where(y!=0)
 rows['signs']=compare_predictions({k:v[i,j]for k,v in graded.items()},tests,y[i,j]>0,i,z['ids'][i,j],a['groups'],'native')
 stem='calendar_spatial_stack'
 done(stem,[out]+[table(stem+'_'+label,values)for label,values in rows.items()],
    code={k:sha(HERE/(k+'.py'))for k in FILES+('spatial_stack18','calendar_order18')},proof=pin,
    folds=proofs,tests=tests,orders=fingerprint(orders),tested=len(orders),seconds=time.time()-t,
    scope='Original matched historical training, grouped development. No temporal claim for the complete legacy predictor.')
 log('calendar stack',max((r for r in rows['summary']if r['reference']=='best'),key=lambda v:v['map10']))
def verify():
 a=bank()
 for k in range(4):
  cards=proof(k,a,np.flatnonzero(a['fold']==k))
  print(k,[pin[:12]for _,pin in cards])
if __name__=='__main__':verify()if '--verify'in sys.argv else run()
