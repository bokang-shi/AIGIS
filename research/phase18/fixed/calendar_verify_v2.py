"""Full original grouped replay of the historical package on the native slate.

All features are reconstructed from the raw molecular strings and frozen
upstream molecular views and slots. The reference score packets are opened
only after the fresh forward pass and batch-independence check are sealed.
"""
from calendar_pack18 import *
import calendar_service_v2 as service
import calendar_repair18 as fix
from scipy.special import log_expit
import series_service_verify18 as checks
from rdkit import RDLogger
CASES=F_OUT/'service_v2'
PREFIX='calendar_verify_v2_'
BLOCK=128
def package():
 receipt=REPORT/'calendar_service.json';r=json.loads(receipt.read_text())
 assert r['model_count']==40 and r['role']==service.ROLE and r['queries_in_package']==0
 assert r['files'][MANIFEST.name]==sha(MANIFEST)and r['reports']==RECEIPTS and r['code']==service.source()
 assert r['source']==sha(HERE/'calendar_pack18.py')
 assert sha(receipt)==fix.RECEIPT and sha(MANIFEST)==fix.MANIFEST
 fix.signatures()
 return sha(receipt),sha(MANIFEST)
def subject(k):
 assert sha(ORIGINAL)==OLD_PINS[ORIGINAL.name]and sha(DIRECTION)==OLD_PINS[DIRECTION.name]
 cfg=status(f'series_bridge_calendar_{k}')['configuration']
 fields=candidate_names(k,cfg)
 x=read(nested_source(6+k,k),'query','ids','x')
 table=read(ORIGINAL,'fold','smiles_bytes','smiles_offset','group')
 rows=np.flatnonzero(table['fold']==k)
 np.testing.assert_array_equal(rows,x['query'])
 assert digest(np.unique(table['group'][rows]))==cfg['held_groups']
 p=table['smiles_bytes'].tobytes();ix=table['smiles_offset']
 words=[p[ix[i]:ix[i+1]].decode('utf8')for i in rows]
 fp=read(DIRECTION,'fp')['fp'][rows]
 assert x['x'].shape==(204,len(rows),72)
 return dict(q=rows,strings=np.asarray(words),packed=fp,ids=x['ids'],x=x['x'].transpose(1,2,0).astype('f2')),fields
def predict(model,subject,select):
 strings=subject['strings'][select].tolist();ids=subject['ids'][select]
 historical=model.historical(strings,subject['packed'][select],ids)
 views,agreement=model.scored(ids,subject['x'][select],historical.priors)
 y=dict(q=subject['q'][select],ids=ids,agreement=agreement,nominees=historical.nominees,context=historical.context,
    descriptors=historical.descriptors,repeats=historical.repeated,**historical.bank)
 for name in service.TASKS:y['prior_'+name]=historical.priors[name]
 for name in service.ARMS:y[name]=np.stack([views[name][k]for k in service.ROLES],axis=-1)
 return y
def concatenate(paths):
 parts=[read(p)for p in paths]
 assert len({tuple(v)for v in parts})==1
 return {k:np.concatenate([v[k]for v in parts])for k in parts[0]}
def output(k):return CASES/f'verify_{k}.npz'
def verify_scores(k,z):
 q=z['q'];valid=z['ids']>=0
 tags={};nominations={}
 def original(path,name,*fields):
  info=status(name)
  assert sha(path)==info['files'][path.name]
  return read(path,*fields)
 def compare(name,expected,actual):
  assert expected.shape==actual.shape
  different=expected!=actual
  changed=different.reshape(len(q),-1).any(1)
  tags[name]=dict(changed_values=int(different.sum()),values=int(expected.size),queries=int(changed.sum()),
      max_abs=float(np.max(np.abs(expected.astype('d')-actual.astype('d')))),affected=q[changed][:48].tolist())
  if expected.dtype.kind=='f'and expected.shape==valid.shape:
   tags[name].update(checks.errors(expected[valid].astype('d'),actual[valid].astype('d')))
   left=np.argsort(-np.where(valid,expected,-np.inf),axis=1,kind='stable')[:,:10]
   right=np.argsort(-np.where(valid,actual,-np.inf),axis=1,kind='stable')[:,:10]
   tags[name]['rank_changes']=int((left!=right).any(1).sum())
 bank=original(F_OUT/'banks/interval_6.npz','series_wide_neighbors_6')
 for name in ('binary',*service.rt.CHANNELS):
  for marker in ('id','sim'):
   key=name+'_'+marker;compare(key,bank[key][q],z[key])
 meta=original(paths(True,6)/'slates.npz','series_original_roles_6','ids','context','descriptors')
 compare('nominees',meta['ids'][q,:128],z['nominees']);np.testing.assert_array_equal(meta['ids'][q,128:],z['ids'])
 for key in ('context','descriptors'):compare(key,meta[key][q],z[key])
 folder=score_dirs(True)[0]
 for task in service.TASKS:
  key='prior_'+task
  stored=original(folder/(key+'_6.npz'),'series_original_'+key,'scores')
  expected=np.where(valid,stored['scores'][q,128:],0.)
  compare(key,expected,z[key])
 direct=original(folder/'bridge'/f'calendar_{k}.npz',f'series_bridge_calendar_{k}','q','ids',*service.ARMS)
 np.testing.assert_array_equal(direct['q'],q);np.testing.assert_array_equal(direct['ids'],z['ids'])
 heads={}
 for arm in service.ARMS:
  heads[arm]={}
  for j,name in enumerate(service.ROLES):
   expected=direct[arm][:,:,j]
   compare(arm+'_'+name,expected,z[arm][:,:,j])
   heads[arm][name]=expected
 agreement=service.confidence(z['ids'],heads['distilled'],heads['native'])
 compare('agreement',agreement,z['agreement'])
 return tags
def run(k):
 assert ON_CX3 and 0<=k<4
 RDLogger.DisableLog('rdApp.warning')
 t=time.time();receipt,manifest=package()
 source,fields=subject(k)
 model=service.Calendar(STORE,receipt=manifest,fold=k,threads=THREADS)
 assert model.native==fields
 configuration=dict(recovery=fix.signatures(),source=sha(Path(__file__)),service=receipt,package=manifest,role='original_only',
    query_ids=digest(source['q']),rows=len(source['q']),outer=k,block=BLOCK,threads=THREADS)
 key=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
 files=[];resume=0;start=time.time();cache=F_TEMP/'service'/key[:24];cache.mkdir(parents=True,exist_ok=True)
 for i in range(0,len(source['q']),BLOCK):
  p=cache/f'{i:05d}.npz';card=p.with_suffix('.json')
  if p.exists()and card.exists()and json.loads(card.read_text())==dict(key=key,sha=sha(p)):
   resume+=1
  else:
   y=predict(model,source,slice(i,i+BLOCK))
   put(p,**y);jwrite(card,dict(key=key,sha=sha(p)))
  files.append(p)
  if len(files)%4==0:log('fresh original queries',k,i+len(read(p,'q')['q']),round(time.time()-start,2),worker.memory())
 result=concatenate(files)
 query=source['q'];np.testing.assert_array_equal(result['q'],query)
 review=np.r_[len(query)-1,0,7,18,2,0,np.arange(28,4,-1)]
 for test in (review,review[1:2]):
  y=predict(model,source,test)
  for tag,val in y.items():np.testing.assert_array_equal(result[tag][test],val)
 del model,source;gc.collect()
 f=compressed(output(k),**result)
 elapsed=time.time()-start
 meta=verify_scores(k,result);rows=[]
 for name,m in meta.items():rows.append(dict(name=name,**m))
 repeat=result['repeats']
 assert repeat.shape==(len(query),3)
 log('verified fresh features',k,meta['agreement'],repeat.sum(0).tolist())
 name=PREFIX+str(k)
 done(name,[f,table(name+'_parity',rows)],configuration=configuration,signature=key,score_identity=meta,
    duplicates=repeat.sum(0).tolist(),any_repeat=int(repeat.any(1).sum()),restored=resume,reordered=len(review),
    singleton=1,reordered_exact=True,prediction_seconds=elapsed,total_seconds=time.time()-t,peak_mib=worker.memory(),
    note='Legacy 72-slot features are upstream inputs. All supplemental historical retrieval and learned heads regenerated. This is a software replay, not a new statistical evaluation.')
if __name__=='__main__':run(SLOT-1)

