"""Sparse case-control GBDTs and ordinal retrieval. Very late labels never loaded.
Fit to the historical same-document and chemistry-excluded pseudoquery panels.
"""
from field_data18 import *
from field_design18 import assemble
import argparse
if LOCAL:sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import lightgbm as lgb
CASES=('direct','retrieval','rank','exposure','sign','shuffle','rare','potency','broad')
SEED=110903
def options(mode,probe=False):
 classification=mode not in ('rank','potency')
 objective='binary'if classification else ('lambdarank'if mode=='rank'else'huber')
 trainer=dict(objective=objective,num_threads=TH,force_col_wise=True,deterministic=True,seed=SEED,
  feature_fraction=.81,bagging_fraction=1. if mode=='rank'else .87,bagging_freq=0 if mode=='rank'else 2,
  learning_rate=.067,num_leaves=47 if mode not in ('sign','shuffle','potency')else 29,max_depth=11,
  min_data_in_leaf=127 if mode not in ('sign','shuffle','potency')else 74,
  max_bin=127,lambda_l2=4.5,lambda_l1=.11,verbosity=-1)
 if mode=='rank':trainer.update(label_gain=[0.,.12,1.],lambdarank_truncation_level=11,lambdarank_norm=True)
 if mode=='potency':trainer['alpha']=.87
 return trainer,4 if probe else (176 if mode in ('sign','shuffle','potency')else 288)
def training(mode,probe):
 reg=signed_array(PRIVATE/'publication/results/episodes/donors/reference.npz',REFERENCE,['origin'])['origin']
 lookup=annotations(reg);offset=0
 rng=np.random.default_rng(SEED)
 groups=[];mat=[];observations=[];values=[];weights=[];rec=[]
 for a,b in records('training'):
  n=len(b['ids'])
  assert np.array_equal(reg[offset:offset+n],b['origin'])
  x,base=assemble(a,b,mode=='direct',mode=='broad')
  t,px=query_labels(np.arange(offset,offset+n),b['ids'],lookup)
  offset+=n
  # Measured sign and exact potency heads never see unmeasured negatives.
  # Retrieval needs missing pairs in its denominator, subsampled with
  # inverse propensity to restore exposure frequencies. For LambdaRank
  # optimise the contest on the sampled pool with all positives retained.
  j=np.arange(x.shape[1])[None]
  mandatory=(t>=0)|(j<7)|((j-base.sum(1,keepdims=True))%64<3)
  prob=np.where(mandatory,1.,.085)
  take=prob>rng.random(t.shape)
  if mode=='direct':take&=base
  if mode in ('sign','shuffle'):take=t>=0
  if mode=='potency':take=np.isfinite(px)
  if mode=='rank':take&=(t==1).any(1,keepdims=True)
  w=np.ones(t.shape,'f')if mode=='rank'else (1./prob).astype('f')
  if mode=='rare':w*=np.exp((5.9-x[:,:,0])*.284).clip(.44,5.2)
  count=take.sum(1);groups.extend(count[count>0].tolist())
  observations.append(t[take]);weights.append(w[take]);values.append(px[take]);rec.append(b['ids'][take])
  mat.append(x[take])
  if offset%32768==0:stamp(mode,'read',offset,tuple(mat[-1].shape))
  if probe:break
 assert offset==(4096 if probe else 213310)
 del lookup
 x=np.concatenate(mat);del mat
 t=np.concatenate(observations);receptors=np.concatenate(rec);w=np.concatenate(weights)
 assert len(x)==sum(groups)and w.min()>0
 if mode=='potency':y=np.concatenate(values).astype('f')
 elif mode=='rank':y=(t+1).astype('i4')
 elif mode=='exposure':y=(t>=0).astype('i4')
 else:y=(t==1).astype('i4')
 summary=dict(rows=len(t),columns=x.shape[1],queries=offset,groups=len(groups),counts=np.bincount(t+1).tolist(),permutes=0)
 if mode=='shuffle':
  perm=np.argsort(receptors,kind='stable')
  z=y.copy()
  for p in np.split(perm,np.nonzero(np.diff(receptors[perm]))[0]+1):z[p]=y[rng.permutation(p)]
  assert np.array_equal(np.bincount(receptors,weights=y),np.bincount(receptors,weights=z))
  summary['permutes']=int((z!=y).sum());assert summary['permutes']>0
  y=z
 stamp(mode,'training',summary)
 return lgb.Dataset(x,label=y,weight=w,group=groups if mode=='rank'else None,free_raw_data=True),summary
def replay(model,mode,arm,stop,probe):
 scores=[];bases=[];orders=[];origin=[]
 for a,b in records(arm):
  n=len(b['ids'])
  v,base=assemble(a,b,mode=='direct',mode=='broad')
  outputs=[]
  for t in sorted(set([min(80,stop),stop])):
   z=model.predict(v.reshape(n*WIDTH,-1),raw_score=True,num_iteration=t,num_threads=TH).reshape(n,WIDTH)
   assert np.isfinite(z).all()
   if not scores:
    ii=np.array([2,0,1,0,n-1])
    r={k:a[k][ii] for k in ('ids','features')};s={k:b[k][ii] for k in ('ids','features')}
    twin,sel=assemble(r,s,mode=='direct',mode=='broad')
    assert np.array_equal(twin,v[ii])and np.array_equal(sel,base[ii])
    repeat=model.predict(twin.reshape(len(ii)*WIDTH,-1),raw_score=True,num_iteration=t,num_threads=TH)
    np.testing.assert_allclose(repeat,z[ii].ravel(),rtol=1.e-8,atol=1.e-8)
   outputs.append(z.astype('f2'))
  scores.append(np.stack(outputs,axis=2))
  bases.append(base);orders.append(b['ids']);origin.append(b['origin'])
  if probe:break
 out=dict(head=np.concatenate(scores),base=np.concatenate(bases),ids=np.concatenate(orders),origin=np.concatenate(origin))
 stamp(mode,arm,out['head'].shape,np.round(np.percentile(out['head'],[1,50,99]),3))
 return out
def run(mode,probe):
 label='field_tree_'+mode
 paths=M/'field_trees';f=paths/(mode+'.txt');spec=paths/(mode+'.json')
 params,stop=options(mode,probe)
 identity=dict(mode=mode,registry=sha(Path(__file__).with_name('field_sources18.json')),design=sha(Path(__file__).with_name('field_design18.py')),
   source=sha(Path(__file__)),lgb=lgb.__version__,options=params,rounds=stop,historical=GUARD,assay=ASSAY,geometry=EARLY)
 model=None
 if not probe and (J/(label+'.json')).is_file():
  assert verified(label)['meta']==identity;return
 if not probe and spec.is_file():
  rec=load(spec);assert rec['identity']==identity and sha(f)==rec['sha']
  model=lgb.Booster(model_file=str(f))
 if model is None:
  sample,meta=training(mode,probe)
  gc.collect(); start=time.time()
  def show(t):
   if (t.iteration+1)%40==0:stamp(mode,'fit',t.iteration+1,'seconds',round(time.time()-start,2))
  model=lgb.train(params,sample,num_boost_round=stop,callbacks=[show])
  stamp(mode,'fitted',model.current_iteration(),round(time.time()-start,3))
  del sample;gc.collect()
  if not probe:
   temp=tmp(f);model.save_model(str(temp));temp.replace(f)
   write(spec,dict(identity=identity,sha=sha(f),meta=meta,importance=model.feature_importance('gain').tolist()))
   model=lgb.Booster(model_file=str(f))
 files=[f,spec]
 for arm in ('offaxis','supported_late'):
  v=replay(model,mode,arm,stop,probe)
  if not probe:
   out=O/'field_trees'/mode/(arm+'.npz')
   p=tmp(out)
   with p.open('wb')as stream:np.savez_compressed(stream,**v)
   p.replace(out);files.append(out)
 if not probe:done(label,files,meta=identity)
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--probe',action='store_true')
 parser.add_argument('--modes',nargs='+',choices=CASES)
 par=parser.parse_args();torch.set_num_threads(1)
 for mode in par.modes or [CASES[SLOT-1]]:run(mode,par.probe);gc.collect()
if __name__=='__main__':main()
