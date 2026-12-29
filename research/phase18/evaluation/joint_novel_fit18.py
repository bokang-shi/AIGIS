"""Learn first-study recognition on the pre-2024 forecast only.

The historical risk set is restricted to then-unseen interactions. Late
comparison labels and library composition never enter training. All fitting
receptors have left the risk set before the later observation period.
"""
from joint_panel_fit18 import *
from joint_broad_identity18 import canonical
from joint_broad_service18 import search as neighbourhood
import joint_novel_evidence18 as ne
DATES=('2021_04','2023_05')
FILES={
 'publication/results/horizon/aggregate_forward.npz':'cda2f27636f45854c86db4fe3e5dddab2ba68b67da2a4d4fc2e7945e6c3b590b',
 'publication/results/horizon/2021_04/episodes.npz':'cfbd6708cfe359ffc912d55f9052f7d9b90f0b95992f426156247c43b0027391',
 'publication/results/timeline/2021_04.npz':'1cac9c08b39fae4dc2428746d792be8f8f836dc4a35daebf6e9e17a319553663',
 'publication/results/timeline/2023_05.npz':'e84d340bd3044e767be62501901c874d1b67dcacf49b2d03d8941e1e689382e9'}
TASK=('primary','independent','equal_target','positive','recognition','without_frequency')
def source_data():
 root=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'
 assert sha(SPEC)==SIG
 f=custody(('reference','prints','study','history','guard','axis'),True)
 records={}
 for path,(title,part) in zip(FILES,[('horizon_mix_forward',0),('horizon_historical_2021_04',1),
                  ('time_feature_2021_04',2),('time_feature_2023_05',3)],strict=True):
  journal=root/f'publication/journal/{title}.json'
  values={k.replace(chr(92),'/'):v for k,v in jsonread(journal)['files'].items()}
  assert values[path]==FILES[path]==sha(root/path)
  records[title]=sha(journal)
 fore,events,period,later=[root/name for name in FILES]
 prior=read(period,'risk')['risk'];present=read(later,'risk')['risk']
 assert prior.shape==present.shape==(ep.N,)and prior.sum()==18900 and present.sum()==18836
 y=read(events,'queries','novel','pair','receptor','sign','papers')
 x=read(fore,'origin',*ne.CHANNEL)
 idx=np.flatnonzero(y['novel']);orig=x['origin']
 assert len(orig)==3220 and np.array_equal(orig,y['queries'][idx])
 ref=read(f['reference'],'index','neutral','conn')
 ref_id=np.searchsorted(ref['index'],orig)
 assert np.array_equal(ref['index'][ref_id],orig)
 historical=read(f['history'],'tr')['tr']
 v=read(f['guard'],'conservative_keep17','conservative_veto_chem17')
 i=read(f['study'],'i')['i']
 assert v['conservative_keep17'][historical].all()
 rejected=i[historical[~v['conservative_veto_chem17'][historical]]]
 assert not np.isin(orig,rejected).any()
 votes=np.stack([x[k]for k in ne.CHANNEL],axis=1)
 assert prior[votes].all()
 active=prior[y['receptor']]
 changed=active&(y['sign']<0)
 keep=active&(y['sign']>=0)
 query=np.searchsorted(idx,y['pair'][keep]);target=y['receptor'][keep].astype('i4')
 assert np.array_equal(idx[query],y['pair'][keep])
 assert len(np.unique(query*ep.N+target))==len(target)
 assert not present[target].any()
 sign=y['sign'][keep].astype('i1')
 assert set(sign)=={0,1}and (int((sign==1).sum()),int((sign==0).sum()),int(changed.sum()))==(2297,1740,3)
 fp=np.load(f['prints'],allow_pickle=False,mmap_mode='r')[orig]
 names=[np.char.zfill(ref[k][ref_id].astype('U14'),14)for k in ('conn','neutral')]
 reps,cluster,_=canonical(fp,*names)
 peers,similarity=neighbourhood(fp,*names)
 assert not ((cluster[peers]==cluster[:,None])&(peers>=0)).any()
 info=dict(query=stamp(orig),n=len(orig),positives=int((sign==1).sum()),weak=int((sign==0).sum()),
    dropped=int(changed.sum()),proteins=len(np.unique(target)),active_proteins=len(np.unique(target[sign==1])),
    risk=int(prior.sum()),present=int(present.sum()),overlap=int(present[target].sum()),
    covered=int((similarity.max(1)>ne.MIN).sum()),representatives=len(reps),receipts=records)
 print(info,flush=True)
 return votes,query,target,sign,peers,similarity,reps,info
def extract(data,probe):
 v,i,t,s,p,w,r,card=data
 if probe:
  rows=412
  p=p[:rows];w=w[:rows]
  take=i<rows;i=i[take];t=t[take];s=s[take]
 else:rows=len(p)
 y=np.full((rows,ne.SHORT),-1,'i1')
 top=np.empty(y.shape,'i4');features=None
 for start,result in ne.batches(v[:rows],v,p,w,r):
  ids,names,x,variants=result
  if start==0:features=np.empty((rows,ne.SHORT,len(names)),'f2')
  section=slice(start,start+len(ids));top[section]=ids;features[section]=x
  if start%1024==0:print('features',start,flush=True)
 hit=top[i]==t[:,None]
 h,o=np.nonzero(hit)
 y[i[h],o]=s[h]
 assert np.isin(y,[-1,0,1]).all()and np.isfinite(features).all()
 info=dict(nominations=stamp(top),count=len(h),active=int((y==1).sum()),weak=int((y==0).sum()),
   active_targets=len(np.unique(top[y==1])),positive_queries=int((y==1).any(1).sum()),
   features=stamp(features),observations=stamp(y))
 print('training',info,flush=True)
 return features,names,y,top,info
def design(tag,cols,features,y,top):
 mask=np.ones(len(cols),bool)
 if tag=='independent':mask=np.array([n.startswith('own_')or n.startswith('self_')for n in cols])
 if tag=='without_frequency':
  mask=np.array([not n.startswith(('background_','lift_','specific_','peer_series'))for n in cols])
 keep=y>=0 if tag=='positive'else np.ones_like(y,bool)
 truth=(y>=0)if tag=='recognition'else(y==1)
 base=np.maximum(1.,truth.sum(1,keepdims=True))**(-.50)
 weights=np.broadcast_to(base,y.shape).copy()
 if tag=='equal_target':
  support=np.bincount(top[truth],minlength=ep.N)
  power=np.clip((34./np.maximum(1.,support))**.63,.22,6.)
  weights*=np.where(truth,power[top],1.)
 if tag=='positive':
  # No unmeasured event participates in conditional discrimination.
  assert not (y[keep]<0).any()
 weights=weights[keep].astype('f');weights/=weights.mean()
 X=np.ascontiguousarray(features[keep][:,mask])
 return X,truth[keep].astype('i1'),weights,np.array(cols)[mask].tolist()
def fit_novel(tag,features,cols,y,top,root,probe):
 lgb=library()
 x,target,w,names=design(tag,cols,features,y,top)
 params=dict(objective='binary',metric='None',learning_rate=.068,max_depth=5,num_leaves=13,
    max_bin=63,min_data_in_leaf=36 if tag=='positive'else 104,
    lambda_l1=.12,lambda_l2=2.8,min_gain_to_split=.018,
    bagging_fraction=.83,bagging_freq=3,feature_fraction=.79,num_threads=2,
    verbosity=-1,force_col_wise=True,deterministic=True,seed=371173,
    data_random_seed=371173,feature_fraction_seed=371173,bagging_seed=371173)
 rounds=4 if probe else(52 if tag=='positive'else 85)
 dataset=lgb.Dataset(x,label=target,weight=w,feature_name=names)
 tree=lgb.train(params,dataset,num_boost_round=rounds)
 assert tree.current_iteration()==rounds
 subset=x[::max(1,len(x)//512)]
 output=tree.predict(subset,raw_score=True,num_threads=1)
 assert np.isfinite(output).all()
 if probe:return
 path=root/(tag+'.txt')
 if not path.exists():
  tmp=path.with_suffix('.new')
  tree.save_model(str(tmp));tmp.replace(path)
 same=lgb.Booster(model_file=str(path))
 np.testing.assert_array_equal(output,same.predict(subset,num_threads=1,raw_score=True))
 print('fit',tag,'historical examples',len(target),int(target.sum()),sha(path),flush=True)
 return dict(rounds=rounds,columns=names,training=len(target),positives=int(target.sum()),
   parameters=params,digest=sha(path),fixture=stamp(output),split_count=dict(zip(names,map(int,tree.feature_importance()))))
def main(probe):
 register=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25/evaluation/broad_joint/first_study'
 data=source_data();f,cols,y,ids,summary=extract(data,probe);meta=data[-1]
 del data;gc.collect()
 if not probe:register.mkdir(exist_ok=True,parents=True)
 models={}
 for k in TASK:
  models[k]=fit_novel(k,f,cols,y,ids,register,probe);gc.collect()
 if probe:print('passed');return
 note=dict(history=meta,slate=summary,inputs=FILES,models=models,
         teacher=SIG,code={k:sha(HERE/k)for k in ('joint_novel_evidence18.py','joint_novel_fit18.py',
              'joint_broad_service18.py','joint_broad_identity18.py','joint_panel_fit18.py')})
 output=register/'training.json'
 if output.exists():assert jsonread(output)==note
 else:write(output,note)
 print('verified',sha(output),flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run with assertions')
 p=argparse.ArgumentParser()
 p.add_argument('--probe',action='store_true')
 main(p.parse_args().probe)
