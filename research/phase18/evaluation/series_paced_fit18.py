"""FP32-accumulation replay of the dense choice model on the authorized 2022–23 historical transition.

Historical holdouts are entire connected components of papers, ligands,
chemical aliases and measured receptor identities. Training for this layer
does not use the held components' labels. Library covariates come from an
unlabelled historical library including the held rows, a transductive design.
"""
from series_dense_io18 import *
import series_dense_io18 as roots
def archive():return roots.archive()/'paced'
def log_path(slot):return archive()/'dense'/roots.log_path(slot).name
def raw_path(slot):return roots.scratch()/'paced'/roots.raw_path(slot).name
from series_fields18 import Comparison,blocked,COLUMNS
from series_choice18 import components,fit,signed_pairs,standard,MODES,forecast,prototype
from scipy.stats import rankdata
from types import SimpleNamespace
import gc
PINS={'series_paced18.py':'22ef92edb92e1f54b4630011630a04aa3903d28a146ecda5889d61b75a5f4004',
      'series_dense18.py':'87d2756988c88dafd9a7d14d99670375d30c6f4e8fd735f683bc510accde80dc',
      'series_dense_io18.py':'49a171bd586020cadeb3c16a11072d79cbd1603e45011f49458c569c9ec88c2b'}
def input_files(slot):
 note=log_path(slot)
 a=load(note);cfg=a['source']
 assert cfg['contract']==LOCK and cfg['slot']==slot
 for k,h in PINS.items():assert cfg['code'][k]==h
 assert a['rows']==units(slot)[2]-units(slot)[1]
 path=raw_path(slot)
 pin(path,a['dense'])
 profile=read(pin(note.with_suffix('.npz'),a['profile']))
 assert stamp(profile['origin'])==a['positions']
 assert profile['prior'].shape==(5,a['risk'])and profile['basis'].shape==(a['risk'],18)
 return a,profile,path
def historical():
 a,b,p=input_files(1)
 paths=locations()[1]/'evaluation/broad_joint/first_library'
 meta=contract()
 data=read(pin(paths/'registration.npz',meta['registration']))
 y=read(pin(paths/'historical.npz',meta['historical']))
 assert a['risk']==18900 and a['rows']==3220
 assert np.array_equal(data['origin'],b['origin'])
 raw=np.load(p,allow_pickle=False)
 assert raw.shape==(3220,6,18900)
 t=np.searchsorted(b['axis'],y['t']).astype('i4')
 np.testing.assert_array_equal(b['axis'][t],y['t'])
 assert int((y['y']==1).sum())==2297 and int((y['y']==0).sum())==1740
 assert len(np.unique(t))==61 and len(np.unique(t[y['y']==1]))==37
 return SimpleNamespace(raw=raw,prior=b['prior'],basis=b['basis'],axis=b['axis'],origin=b['origin'],
   i=y['i'],t=t,y=y['y'],reports=y['reports'],cluster=data['cluster'],reps=data['representatives'],
   peers=data['peers'],scores=data['weights'],digest=sha(log_path(1)))
def synthetic():
 rng=np.random.default_rng(718)
 n,k=192,475
 axis=np.arange(k)
 t=np.repeat(np.arange(32),6)
 query=np.arange(n);y=rng.integers(0,2,n,dtype='i1')
 cases=rng.normal(size=(n,6,k)).astype('f2')
 cases[query,0,t]+=2.
 peers=(np.arange(1,13)[None,:]+query[:,None])%n
 return SimpleNamespace(raw=cases,prior=rng.normal(size=(5,k)).astype('f'),
    basis=np.linalg.qr(rng.normal(size=(k,9)))[0].astype('f'),axis=axis,origin=query,i=query,
    t=t,y=y,reports=np.stack((query,t)),cluster=query,reps=query,peers=peers,
    scores=rng.uniform(.33,.9,(n,12)).astype('f'),digest='synthetic')
def design(s):
 all0=np.arange(len(s.origin))
 library=Comparison(s.raw,s.prior,s.basis,all0,s.reps,s.peers,s.scores,groups=s.cluster)
 out=np.empty((len(all0),len(s.axis),len(COLUMNS)),'f')
 for first,last,columns in blocked(library,192):out[:,first:last]=columns
 return out
def rank_block(x,v,theta,top=184):
 # Use deterministic accession order for ties at the actual cutoff.
 n=len(v);width=min(top,x.shape[1])
 order=[];score=[]
 for start in range(0,n,96):
  part=x[v[start:start+96]]
  logits=(part.reshape(-1,part.shape[-1])@theta.astype('f')).reshape(part.shape[:2])
  values=np.argsort(-logits,axis=1,kind='stable')[:,:width]
  order.append(values);score.append(np.take_along_axis(logits,values,axis=1))
 return np.concatenate(order),np.concatenate(score)
def measured(x,s,scope,coefs):
 rows=np.flatnonzero(scope)
 valid=scope[s.i]
 q=s.i[valid];t=s.t[valid];y=s.y[valid]
 position=np.searchsorted(rows,q)
 assert np.array_equal(rows[position],q)
 active=y==1
 counts=np.bincount(position[active],minlength=len(rows))
 reports=[];stored={}
 for name,theta in coefs.items():
  top,score=rank_block(x,rows,theta)
  look=top[position]==t[:,None];place=np.where(look.any(1),look.argmax(1)+1,0)
  known=x[q,t]@theta
  line=dict(method=name,reported=len(y),active=int(active.sum()),weak=int((~active).sum()),
      molecules=len(rows),positive=int((counts>0).sum()),targets=len(np.unique(t[active])))
  for h in (1,10,50,184):
   have=(place<=h)&(place>0)
   line['A'+str(h)]=int((have&active).sum());line['W'+str(h)]=int((have&~active).sum())
   line['T'+str(h)]=len(np.unique(t[have&active]))
  ok=active&(place>0)&(place<=10)
  z=np.zeros((len(rows),10),'u1');z[position[ok],place[ok]-1]=1
  ap=(z*np.cumsum(z,axis=1)/np.arange(1.,11.)).sum(1)/counts.clip(min=1.)
  line['map10']=float(ap[counts>0].mean())
  rank=np.unique(t[active]);line['macro10']=float(np.mean([np.count_nonzero(ok&(t==k))/np.count_nonzero(active&(t==k))for k in rank]))
  obs=[]
  for key in np.unique(t):
   select=t==key;a=active[select];u=int(a.sum());w=int((~a).sum())
   if u*w:obs.append(float((rankdata(known[select])[a].sum()-u*(u+1.)/2.)/(u*w)))
  line.update(dual=len(obs),discrimination=float(np.mean(obs))if obs else None)
  reports.append(line)
  stored[name]=s.axis[top].astype('i2')
  stored[name+'_known']=known.astype('f')
 return reports,dict(stored,origin=s.origin[rows],measured=np.flatnonzero(valid))
def run(slot,probe=False):
 t0=time.monotonic()
 assert 1<=slot<=5
 s=synthetic()if probe else historical()
 cluster,fold=components(s.i,s.t,s.reports,s.cluster)
 include=(fold!=slot-2)if slot>1 else np.ones(len(s.raw),bool)
 if not probe:
  assert len(np.unique(cluster))==47 and len(np.unique(fold))==4
  assert len(np.unique(cluster[s.i[s.y==1]]))==32
  path=archive()/'fit'/('final'if slot==1 else 'fold_'+str(slot-2))
  path.mkdir(parents=True,exist_ok=True)
  contract0=dict(source=LOCK,raw=s.digest,slot=slot,groups=stamp(cluster),folds=stamp(fold),training=int(include.sum()),
     fit=stamp(s.origin[include]),code={k:sha(HERE/k)for k in ('series_paced_fit18.py','series_choice18.py','series_fields18.py','series_dense_io18.py')})
  seal=path/'receipt.json'
  if seal.exists():
   earlier=load(seal)
   assert earlier['contract']==contract0
   for k,h in earlier['files'].items():pin(path/k,h)
   print('verified',slot);return
 x=design(s);del s.raw;gc.collect()
 print('features',x.shape,round(time.monotonic()-t0,1),flush=True)
 contrasts=signed_pairs(x,s.i,s.t,s.y,include[s.i])
 scale=standard(x,include)
 weights={};history={};files={}
 for key in MODES:
  start=time.monotonic()
  if not probe:
   card=path/(key+'.json')
   if card.exists():
    a=load(card)
    assert a['contract']==contract0 and a['method']==key and a['columns']==list(COLUMNS)
    weights[key]=np.array(a['coefficient'],'f8');history[key]=a['fit'];files[card.name]=sha(card)
    continue
  coeff,fit0=fit(x,s.i,s.t,s.y,cluster,include,key,contrasts,scale,steps=8 if probe else 32)
  weights[key]=coeff;history[key]=fit0
  print('choice',key,round(time.monotonic()-start,1),fit0,flush=True)
  if not probe:
   text(card,dict(method=key,contract=contract0,fit=fit0,coefficient=coeff.tolist(),columns=list(COLUMNS)))
   files[card.name]=sha(card)
 coefs=forecast(weights)
 compare=~include if slot>1 else include
 report,predicted=measured(x,s,compare,coefs)
 print('assessed',slot,[(r['method'],r['A10'],r['T10'],round(r['map10'],4))for r in report],flush=True)
 if not probe:
  save(path/'forecast.npz',**predicted)
  files['forecast.npz']=sha(path/'forecast.npz')
  text(seal,dict(contract=contract0,parameters={k:v.tolist()for k,v in coefs.items()},
        columns=list(COLUMNS),files=files,job=os.environ['PBS_JOBID'],training=history,
        training_only=slot==1,summary=report,seconds=time.monotonic()-t0))
  print('saved',slot,sha(seal),flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Assertions required')
 a=argparse.ArgumentParser()
 a.add_argument('--slot',type=int,required=True,choices=range(1,6))
 a.add_argument('--probe',action='store_true')
 opt=a.parse_args()
 run(opt.slot,opt.probe)
