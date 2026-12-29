"""Historical, hypothesis-matched co-report and co-activity development worker.

A biological arm and an identical feature-omission control differ only in
additional links between nominated proteins. Both use raw candidate evidence.
Out-of-fold scores from previous fits are used solely at prediction time.
"""
from pair_data18 import *
from pair_rank18 import POLICIES,decide
import argparse
if LOCAL:sys.path.append(str(Path.home()/'Documents/Ballester-runtime/aigis/phase11/2026-12-12/lib'))
import lightgbm as lgb
from scipy.special import expit
THREADS=max(1,int(os.getenv('THREADS','2')))
HEADS=('reported','conditional','joint','supported','transfer')
def config(slot):
 assert 1<=slot<=24
 rep,inner=divmod(slot-1,12);contrast,fold=divmod(inner,6)
 return dict(slot=slot,rep=rep,fold=fold,linked=contrast==0,
      seed=41165+fold*743+rep*1787,negative_rate=FREQ,threads=THREADS)

def fit(inputs,keys,checks,folder,meta,probe):
 features,report,active,direct,transfer,weight=inputs
 assert np.array_equal(report,(direct>=0)&(transfer>=0))
 assert np.array_equal(active,(direct==1)&(transfer==1))
 assert len(keys)==features.shape[1]and np.all(weight>0)
 cfg=meta['config'];heads=[];history=[]
 for head in HEADS:
  tic=time.time()
  unconditional=head in ('reported','joint')
  sel=slice(None)if unconditional else report
  target=dict(reported=report,joint=active,conditional=active,supported=direct==1,transfer=transfer==1)[head]
  y=target[sel]
  wt=weight[sel].copy()
  # For unconditional active retrieval, measured negatives are completely
  # enumerated. Restore the sampling rate of unmeasured controls in this head.
  if head=='joint':wt[report&~active]*=FREQ
  if cfg['rep'] and not unconditional:wt[y]*=.75
  assert np.unique(y).size==2 and np.isfinite(wt).all()
  pars=dict(objective='binary',metric='binary_logloss',deterministic=True,force_col_wise=True,
     num_leaves=(25 if unconditional else 13),max_depth=(8 if unconditional else 5),learning_rate=.065,
     min_data_in_leaf=(85 if unconditional else 24),min_sum_hessian_in_leaf=1.25,
     lambda_l2=4.5,lambda_l1=.12,feature_fraction=.79,bagging_fraction=.93,bagging_freq=2,
     max_bin=127,verbosity=-1,seed=cfg['seed'],num_threads=cfg['threads'])
  rounds=7 if probe else(150 if unconditional else 104)
  if probe:pars.update(min_data_in_leaf=8,min_sum_hessian_in_leaf=.01)
  key=dict(spec=meta,training=checks,params=pars,head=head,rounds=rounds,
       samples=len(y),positives=int(y.sum()),sample_key=stamp(y))
  model_file=folder/f'{head}.txt';receipt=folder/f'{head}.json'
  if receipt.exists()and not probe:
   prev=load(receipt)
   assert prev['key']==key and prev['model']==sha(model_file)
   model=lgb.Booster(model_file=str(model_file))
   row=prev['history']
  else:
   data=lgb.Dataset(features[sel].astype('f'),label=y,weight=wt,feature_name=keys,free_raw_data=True)
   model=lgb.train(pars,data,num_boost_round=rounds)
   del data;gc.collect()
   row=dict(head=head,rounds=model.current_iteration(),samples=len(y),positive=int(y.sum()),seconds=time.time()-tic)
   if not probe:
    write(model_file,lambda f:f.write(model.model_to_string().encode()))
    check=lgb.Booster(model_file=str(model_file))
    test=features[:660].astype('f')
    same(model.predict(test,num_threads=THREADS),check.predict(test,num_threads=THREADS))
    dump(receipt,dict(key=key,history=row,model=sha(model_file)))
    model=check
  assert model.feature_name()==keys
  history.append(row);heads.append(model);log('head',row)
 return heads,history

def forecast(x,ix,model,columns,bank,use):
 allpred=[]
 for j in range(0,len(ix),128):
  index=ix[j:j+128]
  val,names=flatten(pairs(x,index,bank,use))
  assert names==columns and np.isfinite(val).all()
  preds=[]
  for head,mdl in zip(HEADS,model):
   raw=mdl.predict(val,raw_score=True,num_threads=THREADS)
   if head in ('reported','joint'):raw+=np.log(FREQ)
   preds.append(expit(raw))
  allpred.append(np.stack(preds,1).reshape(len(index),12,12,len(HEADS)).astype('f2'))
 del val
 return np.concatenate(allpred)

def score(refs,name,x,ix,folder,spec,models,bank,columns,probe):
 start=time.time()
 base=baseline(refs,name,x,ix)
 ids=x['ids'][ix];prior=x['prior'][ix]
 common=dict(index=ix.astype('i4'),query_origin=x['back'][ix],axis_sha256=AXIS,source_sha=refs[name]['source'],
     input_sha=refs[name]['hash'],ids_sha=stamp(ids),breadth_sha=stamp(base))
 fn=folder/(name+'.npz');raw=folder/(name+'_logits.npz');receipt=folder/(name+'.json')
 if receipt.exists()and not probe:
  prev=load(receipt)
  assert prev['spec']==spec and prev['predictions']==sha(fn)and prev['posteriors']==sha(raw)
  return prev['summary']
 pred=forecast(x,ix,models,columns,bank,spec['config']['linked'])
 assert np.isfinite(pred).all()and pred.max()<=1 and pred.min()>=0
 rank=[]
 for j in range(0,len(ix),512):
  sl=slice(j,j+512)
  rank.append(decide(ids[sl],prior[sl],pred[sl],base[sl],x['direct']))
 order=np.concatenate(rank,axis=1)
 assert order.shape==(len(POLICIES),len(ix),10)
 result=dict(name=name,n=len(ix),index=stamp(common['index']),top=stamp(order),seconds=time.time()-start,
    highest=np.round(np.quantile(pred[:,:,:,2].max((1,2)),[.5,.95,.99,.999]),6).tolist())
 log('predicted',result)
 if not probe:
  save(fn,**common,top=order,names=POLICIES)
  save(raw,**common,ids=ids,prior=prior,pred=pred,heads=HEADS)
  dump(receipt,dict(spec=spec,predictions=sha(fn),posteriors=sha(raw),summary=result))
 return result


def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--slot',type=int,default=int(os.getenv('SLOT','1')))
 ap.add_argument('--probe',action='store_true')
 ap.add_argument('--rows',type=int,default=1540)
 opt=ap.parse_args()
 assert __debug__ and lgb.__version__=='4.6.0'
 cfg=config(opt.slot);probe=opt.probe
 limit=opt.rows if probe else 0
 if limit:assert limit>0
 start=time.time()
 m=authority();bank=relations()
 folder=PDEST/f"slot{cfg['slot']:02d}"
 spec=dict(config=cfg,projection=PROJECTION,manifest=CERT,lgb=lgb.__version__,version='coactivity1',
           scripts={k:sha(HERE/k)for k in ('pair_data18.py','pair_rank18.py','pair_worker18.py','set_data18.py','set_rank18.py')})
 card=folder/'ready.json'
 if card.exists()and not probe:
  info=load(card)
  assert info['spec']==spec and all(sha(folder/f)==v for f,v in info['files'].items())
  log('verified',folder);return
 log('begin',cfg)
 panels=[compact(m,name,limit)for name in HELD]
 data,names,checks=collect(panels,cfg['fold'],bank,cfg['linked'],cfg['seed'])
 log('inputs',data[0].shape,round(time.time()-start,2))
 models,history=fit(data,names,checks,folder,spec,probe)
 del data;gc.collect()
 results=[]
 if cfg['fold']<5:
  for name,x in zip(HELD,panels):
   ix=np.flatnonzero(x['fold']==cfg['fold'])
   assert len(ix)
   results.append(score(m,name,x,ix,folder,spec,models,bank,names,probe))
  del x
 del panels;gc.collect()
 if cfg['fold']==5 or probe:
  for name in TEST:
   x=compact(m,name,128 if probe else 0)
   results.append(score(m,name,x,np.arange(len(x['ids'])),folder,spec,models,bank,names,probe))
   del x
 if not probe:
  tasks=HELD if cfg['fold']<5 else TEST
  assert tuple(v['name']for v in results)==tasks
  files=[h+k for h in HEADS for k in ('.txt','.json')]+[n+k for n in tasks for k in ('.npz','_logits.npz','.json')]
  info=dict(spec=spec,history=history,columns=names,checks=checks,rules=POLICIES,
     job=os.getenv('PBS_JOBID','local'),scores=results,files={f:sha(folder/f)for f in files},elapsed=time.time()-start)
  dump(card,info)
 log('completed',opt.slot,'seconds',time.time()-start,'probe',probe)
if __name__=='__main__':main()

