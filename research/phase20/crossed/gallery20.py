"""Validated pairs of generated molecular conformers plus matched protein views. No fitting."""
from base20 import *
from collections import Counter
INPUT=X/'inputs/chemistry'
UNI=INPUT/'unimol19'
CACHE=X/'results/crossed/unimol19'
TAG='bindingdb'
TOTAL=7476
TARGETS=1231
META=RUN/'unpaired_geometry_a'
RAM=SCR/'unpaired_geometry_a'
COHORT='64279382faa4993c6a7b89f853008511681c6800aea63be225220af0036671f4'
PROBE='6b45598eae4d6781d9fcb85bb2be6390160191b124c61c1e70930acef8ed686f'
T5='7f6688c129feeb3c765f654a789f2efe89f9710aece9c3d2ab55e41b81f00412'
SP='47f6eb8709bf999fdc707b308fee37e61e4bfbd9631c33318349e69e611b084a'
CODES=['gallery20.py','uni_record19.py','uni_coordinates19.py','uni_infer19.py','sa_pool19.py','t5_pool19.py']
def verified(f,stamp):
 assert sha(f)==stamp,f.name
 return f
def record(p,key):return get(verified(p,key))
def source():
 roster=record(UNI/'proof.json',COHORT)
 assert roster['code']==sha(ROOT/'uni_record19.py')
 props=roster['cohorts'][TAG];assert props['n']==TOTAL
 smiles=array(verified(UNI/(TAG+'_source.npz'),props['sha']),['sm'])['sm']
 assert len(np.unique(smiles))==TOTAL
 parity=CACHE/'frozen/probe_bindingdb.json';test=record(parity,PROBE)
 assert test['spec']['program']==sha(ROOT/'uni_infer19.py')
 verified(parity.with_suffix('.npz'),test['sha'])
 assert set(test['evidence'])=={'upstream','positions','singleton','geometry'}
 assert all(x[0]<.006 and x[1]<4.e-5 for x in test['evidence'].values())
 z=pack(TAG,SEEDS[0]);assert len(z['y'])==14928
 np.testing.assert_array_equal(np.unique(z['drug']),np.arange(TOTAL))
 np.testing.assert_array_equal(np.unique(z['t']),np.arange(TARGETS))
 return dict(chemicals=digest(smiles),rows=digest(z['drug']),proteins=digest(z['t']))
def proteins():
 a={}
 for f,key,label in [('saprot19',SP,'struct'),('prott519',T5,'t5')]:
  meta=INPUT/f/(TAG+'_pooled.json')
  d=record(meta,key)
  assert d['code']==sha(ROOT/('sa_pool19.py'if f=='saprot19'else't5_pool19.py'))
  p=verified(meta.with_suffix('.npz'),d['sha'])
  with np.load(p)as z:
   x=z['x'].astype('f')
   assert len(x)==TARGETS and np.isfinite(x).all()
   a[label]=x
   if f=='saprot19':
    assert tuple(z['channels'])==('intact','masked','permuted')and not d['held_label_inputs']
    assert x.shape==(TARGETS,3,4,1280) and z['missing'].sum()==1
    a['available']=~z['missing']
    lengths=z['length']
   else:np.testing.assert_array_equal(lengths,z['length'])
  log('TARGETS',label,x.shape)
 return a
def molecules():
 # Use A and B separately, unlike the delayed historical task pooling them.
 views=['plane','geometry_a','geometry_b','scramble']
 h=np.zeros((TOTAL,4,4,512),'f')
 both=np.zeros(TOTAL,bool);valid=np.zeros(TOTAL,bool)
 support=np.zeros(TOTAL,np.int16)
 evidence=[]
 for j,ix in enumerate(np.array_split(np.arange(TOTAL),8)):
  key=f'{TAG}_{j:02d}';p=CACHE/'coordinates'/(key+'.json');f=CACHE/'frozen'/(key+'.json')
  pair=get(f);ref=get(p)
  assert ref['spec']['source']==COHORT and ref['spec']['tag']==TAG
  assert ref['spec']['program']==sha(ROOT/'uni_coordinates19.py')
  assert pair['spec']==dict(program=sha(ROOT/'uni_infer19.py'),input=sha(p),views=views,source=COHORT)
  c=array(verified(p.with_suffix('.npz'),ref['sha']),['ids','length','tokens','coord','components','status','flags'])
  q=array(verified(f.with_suffix('.npz'),pair['sha']),['ids','features','valid'])
  np.testing.assert_array_equal(c['ids'],ix);np.testing.assert_array_equal(q['ids'],ix)
  np.testing.assert_array_equal(q['valid'],c['length']>0)
  assert pair['valid']==q['valid'].sum() and dict(Counter(c['status'].tolist()))==ref['coverage']['status']
  assert np.isfinite(c['coord']).all()and np.max(np.abs(c['coord'].mean(2)))<2.e-5
  assert q['features'].shape==(len(ix),4,4,512)
  h[ix]=q['features']
  valid[ix]=q['valid'];support[ix]+=1
  both[ix]=(~np.isin(c['flags'],['embedding_failed','none','order','invalid'])).all(1)
  evidence.append(dict(block=key,positions=digest(ix),geometry=sha(p),embedding=sha(f),job=pair['job']))
  log('COVERED',key,len(ix),int(both[ix].sum()))
 assert (support==1).all()and np.isfinite(h).all() and not (both&~valid).any() and (h[~valid]==0).all()
 return dict(molecular=h,paired=both,valid=valid),evidence
def main():
 META.mkdir(parents=True,exist_ok=True);RAM.mkdir(exist_ok=True,parents=True)
 pins={k:sha(ROOT/k)for k in CODES}
 role=source();p=proteins();m,receipt=molecules()
 store={}
 for k,v in {**m,**p}.items():
  f=RAM/(k+'.npy');np.save(f,v,allow_pickle=False);store[k]=dict(shape=list(v.shape),sha=sha(f))
 note=dict(inputs=role,assets=store,coordinates=receipt,aligned=int(p['available'].sum()),cohort=COHORT,probe=PROBE,t5=T5,structure=SP,
   valid=int(m['valid'].sum()),paired=int(m['paired'].sum()),program=pins,source=TAG)
 write(META/'verified.json',note)
 log('VERIFIED',sha(META/'verified.json'),note['valid'],note['paired'])
if __name__=='__main__':main()
