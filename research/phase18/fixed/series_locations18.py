"""Sealed paths and provenance checks for the two non-interchangeable roles."""
from series_full18 import *
BASE=(RUN/'inputs/fixed'if ON_CX3 else B)/'scores.npz'
BASE_SHA='aac6555922b53e7e34a1889aff83751e3cf8776d1857e1663ce91a76ed31ce18'
EXTRA=(RUN/'inputs/fixed'if ON_CX3 else SERIES)/'series_extra.npz'
EMBED=(RUN/'inputs/training'if ON_CX3 else T/'protein')/'molecule.npy'
SUPPORT=(RUN/'inputs/evaluation'if ON_CX3 else B.parent/'evaluation')/'supported_late_features.npz'
EMBED_PINS={'series_extra.npz':'3e520f1b068b4bbb6c70802fb85bb6fe8629766b78ac74495bc522160604adcb',
 'molecule.npy':'72fb177ccad65a552bb91996e8cccab99d73dd69483cf1698e3894507ec6dbad',
 'supported_late_features.npz':'1961634b30745257e62eb27be3a2ea7f5473de07516784c223355177c133489b'}
def role(wide):return 'original'if wide else 'registered'
def receipt(wide,slot):
 assert slot in (F_COUNTS if wide else range(1,7))
 return 'series_'+role(wide)+'_roles_'+str(slot)
def paths(wide,slot):
 return (F_OUT if wide else SERIES)/'roles'/str(slot)
def score_dirs(wide):
 return SERIES/role(wide)/'heads',PERSIST/role(wide)/'models',TEMP/role(wide)/'fit'
def bank_check(wide,slot):
 stem='series_wide_neighbors_'if wide else'series_neighbors_'
 card=REPORT/(stem+str(slot)+'.json')
 data=json.loads(card.read_text())
 path=(F_OUT if wide else SERIES)/'banks'/f'interval_{slot}.npz'
 assert data['files'][path.name]==sha(path)
 if wide:
  assert data['configuration']['inputs']==FULL_PINS and data['configuration']['index']==full_index_card()
 else:
  assert data['configuration']['index']==index_card()
  expected={**PINS,**OLD_PINS}if slot==6 else PINS
  assert data['configuration']['inputs']==expected
  if slot==6:
   for k,v in data['files'].items():
    if k.startswith('legacy_'):assert sha(MODEL/k)==v
 return path,data,sha(card)
def slot_ids(wide):
 return (1,2,3,4,6)if wide else(1,2,3,4,5,6)
def slates(wide,slot,validate_matrix=True):
 # The feature matrix lives on shared scratch and is derived exclusively
 # from the signed molecular inputs and historical training roster.
 stem=receipt(wide,slot)
 card=REPORT/(stem+'.json')
 z=json.loads(card.read_text())
 assert z['role']==role(wide)and z['band']['slot']==slot
 path=paths(wide,slot)/'slates.npz'
 assert z['files'][path.name]==sha(path)
 item=read(path)
 m=Path(z['matrix'])
 if validate_matrix:assert sha(m)==z['matrix_digest']
 x=np.memmap(m,mode='r',dtype='f2',shape=tuple(z['shape']))
 assert x.shape[:2]==item['ids'].shape and x.shape[-1]==len(z['layout']['features'])
 assert item['context'].shape[1]==len(z['layout']['context'])
 assert digest(item['query'])==z['band']['scoring_rows']
 return x,item,z,sha(card)
def embeddings(wide,slot,queries):
 assert slot in slot_ids(wide)
 if slot==6:
  assert sha(ORIGINAL)==OLD_PINS[ORIGINAL.name]
  g=read(ORIGINAL,'molecule')['molecule']
  assert np.array_equal(queries,np.arange(N)+(M if wide else UNION))
 elif slot==5:
  assert not wide and sha(SUPPORT)==EMBED_PINS[SUPPORT.name]
  assert np.array_equal(queries,np.arange(FRESH)+HISTORICAL)
  g=read(SUPPORT,'molecule')['molecule']
 else:
  assert sha(EMBED)==EMBED_PINS[EMBED.name]
  old=np.load(EMBED,mmap_mode='r')
  if wide:
   assert sha(EXTRA)==EMBED_PINS[EXTRA.name]
   z=read(EXTRA)
   prior=z['prior'];missing=z['missing']
   idx=np.full(M,-1,'i4');idx[prior]=np.arange(len(prior))
   which=idx[queries];keep=which>=0
   assert np.all(idx[missing]==-1)and len(prior)+len(missing)==M
   loc=np.searchsorted(missing,queries[~keep])
   assert np.array_equal(missing[loc],queries[~keep])
   g=np.zeros((len(queries),384),'f')
   g[keep]=old[which[keep]]
   g[~keep]=z['molecule'][loc]
  else:
   assert sha(SOURCE)==PINS[SOURCE.name]
   g=old[read(SOURCE,'ligand_index')['ligand_index'][queries]]
 assert g.shape==(len(queries),384)and np.isfinite(g).all()
 return g.astype('f2')
