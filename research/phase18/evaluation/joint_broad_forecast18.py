"""Freeze the development library policies and cache label-free orders."""
from joint_broad_loader18 import *
from joint_broad_service18 import (STRATEGIES,CHEM,DEPTH,individual,compress,score)
import argparse,hashlib
TRIAL=H/'joint_broad_selection.json'
PRIMARY=('dual','dual_agree','dual_review','dual_order')
SENSITIVITY=('bridge','priority','risk','member_only','rank','response','known','unknown','dual_scope','scarcity')
CORE=BASES[:2]
STRESSES=(*MODES,'mixed_random','source_random','forward_random')
ROOT_OUT=DEST/'forecasts'
FILES=('joint_broad_forecast18.py','joint_broad_service18.py','joint_broad_identity18.py','joint_broad_loader18.py',
       'test_joint_broad18.py','joint_broad_input18.py','joint_broad_worker18.py','joint_broad_peers.cpp')
KEYS=dict(zip(BASES,('sure','early','shield')))
def profile(kind):
 if kind=='mixed':return {key:PRIMARY+SENSITIVITY for key in BASES}
 if kind in ('forward','disjoint','source'):
  return {key:PRIMARY+('member_only','bridge')for key in CORE}
 if kind in ('mixed_random','forward_random'):return {key:PRIMARY for key in CORE}
 return {key:PRIMARY[:2]for key in CORE}
def freeze():
 manifest=dict(post_pilot=True,stage='exploratory development',axis=AXIS,guard=GUARD,
    hypotheses=['A peer vote across the two role leaders improves both direct and unfamiliar ranking.',
        'Requiring an additional supported-route vote for unfamiliar additions trades some coverage for fewer weak hits.',
        'Effects outside a reporting or chemistry component should be reported separately.',
        'Retrospective same-library improvement cannot establish performance on later novel queries.'],
    note='A balanced 5302-row pilot included all eligible off-axis molecules and a fixed random sample of supported molecules. The same development data may appear below.',
    input=sha(DEST/'input.json'),remote=sha(EXTERNAL/'peers.json'),history=sha(PROFILE),pilot=sha(DEST/'pilot.npz'),
    script={k:sha(H/k)for k in FILES},fields=list(FIELDS),methods={k:{p:list(v)for p,v in profile(k).items()}for k in STRESSES},
    depths=DEPTH,threshold=CHEM,roles=KEYS,primary={'sure':'dual_agree','early':'dual'},bootstrap_seed=317011)
 if TRIAL.is_file():assert load(TRIAL)==manifest,'Replaced release plan'
 else:dump(TRIAL,manifest)
 return sha(TRIAL)
def verify(name,authority=None):
 p=ROOT_OUT/(name+'.json');f=ROOT_OUT/(name+'.npz')
 note=load(p)
 assert note['name']==name and note['contract']==(authority or sha(TRIAL))and note['data']==sha(f)
 return note
def forecast(a,kind,authority):
 p=ROOT_OUT/(kind+'.json');f=ROOT_OUT/(kind+'.npz')
 if p.is_file():return verify(kind,authority)
 peers,sim=libraries(a,kind)
 n=len(peers);target=profile(kind);names=tuple(target)
 active=np.flatnonzero(((sim>CHEM)&(peers>=0)).any(1))
 predictions={KEYS[base]+'_'+key:a.fields[base].astype('i2',copy=True)for base,items in target.items()for key in items}
 if kind=='mixed':
  for base in BASES:
   predictions[KEYS[base]+'_self']=individual(a.fields,a.known,baseline=base).astype('i2')
 start=time.monotonic()
 # One feature extraction per library. No score or response labels enter.
 for i in range(0,len(active),256):
  ix=active[i:i+256]
  fields=compress(a.query[ix],a.query,peers[ix],sim[ix])
  for base,methods in target.items():
   y,_=score(fields,a.known,base,methods,a.prior)
   for key,v in y.items():predictions[KEYS[base]+'_'+key][ix]=v
 # Each receipt includes an out-of-order repeat of the public field API.
 rng=np.random.default_rng(SEED);q=np.r_[0,len(a.origin)-1,rng.integers(n,size=55),active[:17]]
 for base,methods in target.items():
  check,info=rerank(a.query[q],a.query,peers[q],sim[q],a.known,baseline=base,strategies=methods,
      prior=a.prior,batch=17,explain=True)
  for key,y in check.items():np.testing.assert_array_equal(predictions[KEYS[base]+'_'+key][q],y)
 save(f,**predictions)
 info=dict(name=kind,contract=authority,data=sha(f),bytes=f.stat().st_size,
   distinct=int((a.chem['eligible']&1).sum()),active=len(active),seconds=round(time.monotonic()-start,3),
   rows=n,choices={k:hashlib.sha256(v.astype('<i4').tobytes()).hexdigest()for k,v in predictions.items()})
 dump(p,info)
 print(kind,len(active),len(predictions),round(info['bytes']/2**20,2),'MiB',info['seconds'],'s',flush=True)
 return info
def main():
 p=argparse.ArgumentParser()
 p.add_argument('jobs',nargs='*');p.add_argument('--freeze',action='store_true')
 opt=p.parse_args()
 if not TRIAL.exists()and not opt.freeze:raise ValueError('Missing recorded protocol')
 authority=freeze()
 print('binding',authority,flush=True)
 a=remote(materials());ROOT_OUT.mkdir(exist_ok=True,parents=True)
 for item in opt.jobs or STRESSES:
  assert item in STRESSES
  forecast(a,item,authority);gc.collect()
if __name__=='__main__':main()
