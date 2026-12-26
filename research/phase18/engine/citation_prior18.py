"""Historical first-observation probability with and without language features."""
from citation_moments18 import *
import time_model18 as timing
if LOCAL:sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import lightgbm as lgb
PERIODS=DATES[2:];RECIPES=('structured','topics','rich','permuted')
def models(date):
 rec=verified('cite_fit_'+date,False)
 assert rec['program']==info()and rec['titles']==PIN[date]
 def get(name,*keys):
  f=location(date)/(name+'.npz')
  assert sha(f)==rec['files'][str(f.relative_to(R))]
  return read(f,*keys)
 return get
def append(date,base,term,mode):
 x=term['descriptors'];cols=term['cols'];mask=base['covered']
 assert np.array_equal(mask,term['mask'])
 assert np.array_equal(term['unknown'],np.flatnonzero(base['risk']))
 if mode=='structured':
  return base
 chosen=np.ones(len(cols),bool)
 if mode in ('topics','permuted'):
  chosen=~np.array([k.startswith(tuple(m+'_'for m in CHANNELS))for k in cols])
 y=x[:,chosen].copy()
 if mode=='permuted':
  # Keep the structural design fixed. Break only topic assignment, among
  # receptors at similar levels of research attention.
  order=np.flatnonzero(mask)
  sort=np.argsort(y[order,list(cols[chosen]).index('words_pmid')],kind='stable')
  order=order[sort];rng=np.random.default_rng(1412+int(date[:4]))
  for segment in np.array_split(order,round(len(order)/73.)):
   y[segment]=y[rng.permutation(segment)]
 return dict(base,x=np.column_stack([base['x'],y]),features=np.asarray([*base['features'],*['lit_'+v for v in cols[chosen]]]))
def prior_path(date):return M/'citations'/date/'probability.npz'
def training(date,thin=False):
 tag='cite_prior_'+date
 if (J/(tag+'.json')).exists()and not thin:verified(tag);return
 history=timing.sources(date)
 keys=[*history,date];assert all(int(d[:4])+2<=int(date[:4])for d in history)
 pins=load(HERE/'time_inputs18.json')
 # Labels live exclusively in the earlier time registry. Never use actual
 # developments of the archive being predicted as a training observation.
 original={d:timing.fetch(d,pins)for d in keys}
 aux={d:models(d)('reference','descriptors','cols','mask','unknown')for d in keys}
 dest=location(date)/'likelihood'
 t=time.time();preds={};db={};measures=[]
 files=[]
 for group in RECIPES:
  d={v:append(v,original[v],aux[v],group)for v in keys}
  timing.forms(d);hold=d[date]
  for endpoint in ('event','active'):
   label=group+'_'+endpoint
   meta,raw,trees,co=timing.train(d,date,endpoint,'closed',hold,thin=thin)
   assert meta['train']==history
   preds[label]=raw['combined']
   if date!=LAST:
    score=timing.assess(date,endpoint,group,raw['combined'],hold['risk'],hold[endpoint],hold['non_imputed'],hold['covered'])
    if score:measures.append(score)
   if not thin:
    f=dest/(label+'.npz');save(f,meta=np.array(json.dumps(meta)),coef=co,**{k:np.array(v)for k,v in trees.items()})
    files.append(f)
   db[label]=dict(events=meta['events'],n=meta['rows'],seed=meta['seed'])
  stamp(date,group,round(time.time()-t,2))
 for group in RECIPES:preds[group]=.6*preds[group+'_event']+.4*preds[group+'_active']
 if thin:return
 f=prior_path(date);save(f,risk=original[date]['risk'],**preds);files.append(f)
 if measures:
  f=F/'citations'/(date+'_prior.tsv');table(f,measures);files.append(f)
 done(tag,files,models=db,train=history,period=date,version=lgb.__version__,prior=sha(HERE/'time_model18.py'),inputs={k:pins[k]for k in keys},seconds=time.time()-t)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--date',choices=PERIODS);p.add_argument('--probe',action='store_true')
 a=p.parse_args();assert SCOPE=='publication'
 with threadpool_limits(TH):training(a.date or PERIODS[SLOT-1],a.probe)
