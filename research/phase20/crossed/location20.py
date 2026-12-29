"""Transfer a conditional receptor ranker without inter-molecule panel information."""
from base20 import *
from series20 import calibrate,partition_weight
from scipy.special import softmax
import multiprocessing as mp
HERE=RUN/'location_a'
PINS={'bindingdb':'59135531cd80b40ea0c055aaef37c32f1efd077ca37feb40a1945c9326f60806',
      'biosnap':'0e39e2668409d99f15742d05838be03f4c418eefa63d1e4f42e15cb773ef4f35'}
CHEM=['drug_fp','drug_graph','drug_graph0','drug_graph2','drug_middle','drug_end']

def fit_axis(z,i,seed):
 # Response and panel weights on available historical compounds.
 y=z['y'][i]
 p=z['t'][i]
 d=z['drug'][i]
 fit,ti=np.unique(p,return_inverse=True);ti=ti.ravel()
 ch,di,nn=np.unique(d,return_inverse=True,return_counts=True)
 di=di.ravel();n=nn[di]
 a=np.bincount(di,weights=y)[di];b=n-a
 pair=np.where(a*b>0,np.where(y>0,.5/np.maximum(a,1),.5/np.maximum(b,1)),0.)
 names,w=partition_weight(d,p,z['dc'][i],z['tc'][i],y,V,seed)
 w=np.column_stack([w[:,names.index(k)]for k in ('independent','series_both','all','broad')]+[pair])
 mass=np.zeros((len(fit),w.shape[1]));obs=np.zeros_like(mass)
 np.add.at(mass,ti,w);np.add.at(obs,ti,w*y[:,None])
 assert np.isclose(mass[:,-1].sum(),2*obs[:,-1].sum())
 h=fields(proteins(V,fit))
 stored={};res=0.;value=0.
 for k,K in h.items():
  beta,intercept,err=calibrate(K[np.ix_(fit,fit)].astype('d'),mass,obs)
  stored['b_'+k]=beta
  f=K[:,fit].astype('d')@beta
  value=value+f*(-1 if k=='control'else 1)
  res=max(res,err)
 # Shift from aligned_independent to aligned_both_conditional.
 increment=.35*(value[:,1]-value[:,0])+.60*value[:,4]
 standard=.60*(value[:,3]-value[:,2])
 return np.column_stack([increment,standard,.60*value[:,4]]),dict(fit=fit,**stored),res

def molecular(bank,ask):
 def block(A,b):
  x=np.asarray(A[np.ix_(ask,b)],'f')
  return (x-x.mean(1,keepdims=True))/np.maximum(1.e-5,x.std(1,keepdims=True))
 fp=block(V[CHEM[0]],bank)
 graph=sum(block(V[k],bank)for k in CHEM[1:4])/3
 language=sum(block(V[k],bank)for k in CHEM[4:])/2
 return fp,graph,language

def estimate(z,i,j,values,seed):
 # Average shifts over reported partners of each historical molecule.
 # No attribute of test partners is read by this function.
 m=values
 assert np.isfinite(m).all()
 bank,di,num=np.unique(z['drug'][i],return_inverse=True,return_counts=True);di=di.ravel()
 ask,adr=np.unique(z['drug'][j],return_inverse=True);adr=adr.ravel()
 assert not np.intersect1d(bank,ask).size
 y=z['y'][i]
 def mean(weight):
  s=np.bincount(di,weights=weight)
  w=np.zeros((len(bank),m.shape[1]));np.add.at(w,di,m*weight[:,None])
  return w/np.maximum(s,1.e-9)[:,None]
 v=mean(np.ones(len(i)))
 rng=np.random.default_rng(seed)
 matched=np.arange(len(bank))
 for count in np.unique(num):
  loc=rng.permutation(np.flatnonzero(num==count))
  if len(loc)>1:matched[loc]=np.roll(loc,1)
 np.testing.assert_array_equal(num[matched],num)
 avg=mean(.5+y);low=mean(1.5-y)
 a,b,c=molecular(bank,ask)
 full=.52*a+.26*b+.22*c
 top=min(len(bank),192)
 order=np.argpartition(-full,top-1,axis=1)[:,:top]
 output={}
 def deposit(name,pred):
  assert np.isfinite(pred).all()
  output[name]=pred[adr]
 def features(name,xy,scale,bins):
  if name=='full':l=order
  else:l=np.argpartition(-xy,top-1,axis=1)[:,:top]
  k=np.take_along_axis(xy,l,1)
  weights=softmax(scale*k,axis=1)
  def fitted(a,extra=1.):
   w=weights*extra
   return ((a[l]*w).sum(1)/w.sum(1).clip(1.e-8)-a.mean())
  deposit(name,fitted(v[:,0]))
  if bins:
   deposit('point',fitted(v[:,2]))
   deposit('broad',fitted(v[:,1]))
   deposit('exchange',fitted(v[matched,0]))
   deposit('positive',fitted(avg[:,0]))
   deposit('negative',fitted(low[:,0]))
   deposit('balanced',fitted(v[:,0],np.sqrt(num[l])))
   deposit('sparse',fitted(v[:,0],1./np.sqrt(num[l])))
   deposit('dispersion',fitted(np.abs(v[:,0])))
   # A second outcome-free estimate with a larger bandwidth.
   deposit('confidence',weights.max(1))
 features('full',full,1.10,True)
 features('local',full,2.25,False)
 features('broadband',full,.37,False)
 features('fingerprint',a,.90,False)
 features('learned',.5*(b+c),.90,False)
 return output,bank,v,matched

def compute(task):
 tag,sd,c=task
 z,base=DATA[sd]
 i,j=cut(z['fold'],c)
 disjoint(z,i,j)
 k=f'{sd}_{c:02d}';folder=HERE/'fits'/tag
 path=folder/(k+'.npz');meta=path.with_suffix('.json')
 design=dict(sd=sd,cell=c,tag=tag,source=CODE,axis=AXES,parents=PINS[tag],training=digest(i),test=digest(j),y=digest(z['y'][i]))
 if meta.exists():
  q=get(meta)
  assert q['spec']==design and sha(path)==q['forecast']
  return q
 seed=sd*13+c
 axis,param,err=fit_axis(z,i,seed)
 delta=base['aligned_both_conditional'][j]-base['aligned_independent'][j]
 drift=float(np.max(np.abs(delta-axis[z['t'][j],0])))
 dd=float(np.max(np.abs(axis[z['t'][j],2]-(base['point_base'][j]-base['reference'][j]))))
 if drift>.004 or dd>.004:
  raise ValueError(('incompatible conditional teacher',drift,dd,k))
 if tag=='bindingdb':
  std=base['reference'][j]-base['initial'][j]
  assert np.max(np.abs(std-axis[z['t'][j],1]))<.004
 held=np.full((len(i),3),np.nan)
 for n in sorted(np.unique(z['fold'][i]%4)):
  other=z['fold'][i]%4!=n
  fit=i[other];query=i[~other]
  assert not np.intersect1d(z['tc'][fit],z['tc'][query]).size
  state,params,rep=fit_axis(z,fit,seed+n+1)
  err=max(err,rep)
  held[~other]=state[z['t'][query]]
  param.update({str(n)+'_'+k:v for k,v in params.items()})
 value,bank,v,matched=estimate(z,i,j,held,seed)
 trained,_,own,_=estimate(z,i,j,axis[z['t'][i]],seed)
 value['internal']=trained['full'];value['internal_null']=trained['exchange']
 save(path,held=held,bank=bank,inner=v,internal=own,swap=matched,names=np.asarray(list(value)),query=j,
      offsets=np.column_stack(list(value.values())),train=i,axis=axis,**param)
 packet=dict(spec=design,key=k,forecast=sha(path),axis_error=drift,point_error=dd,optimality=err,training=len(i),test=len(j))
 write(meta,packet);log('VERIFIED',tag,k,drift,err);return packet

def read(tag):
 v=prepare(tag)
 folder=RUN/'compromise_a/report'/tag
 cert=folder/'verified.json'
 assert sha(cert)==PINS[tag]
 rec=get(cert)
 file=folder/'forecasts.npz';assert sha(file)==rec['files'][file.name]
 old=array(file)
 for sd,(z,f)in v.items():
  np.testing.assert_array_equal(z['fold'],old['fold'+str(sd)])
  prev=dict(zip(old['names'].tolist(),old[str(sd)].T,strict=True))
  for term in ('midpoint','point_base','reference','initial'):np.testing.assert_allclose(f[term],prev[term],atol=1.e-6)
  f.update(prev)
 return v

def assemble(tag,ledger):
 data={};known={r['key']:r for r in ledger}
 for sd,(z,b)in DATA.items():
  n=len(z['y']);m=None
  for c in range(16):
   key=f'{sd}_{c:02d}';r=known[key]
   f=HERE/'fits'/tag/(key+'.npz')
   assert r['spec']['source']==CODE and r['forecast']==sha(f)
   info=array(f,['query','names','offsets'])
   _,j=cut(z['fold'],c)
   np.testing.assert_array_equal(j,info['query'])
   if m is None:
    names=info['names'].tolist()
    m=np.full((n,len(names)),np.nan)
   assert info['names'].tolist()==names and np.isnan(m[j]).all()
   m[j]=info['offsets']
  assert np.isfinite(m).all()
  values=dict(zip(names,m.T))
  p={k:b[k]for k in ('midpoint','reference','point_base','aligned_independent','aligned_both_conditional')}
  A=p['aligned_independent'];C=p['aligned_both_conditional'];E=p['point_base']-p['reference']
  p['uncentred']=(A+2*C)/3.
  for k,change in values.items():
   if k=='confidence':continue
   p[k+'_centre']=C-change
   if k in ['full','internal','exchange','local','positive','fingerprint']:
    p[k+'_mixed']=A+(C-change-A)*2/3.
    p[k+'_prior']=A-change
  p['pure_preference']=A+E-values['point']
  p['point_corrected']=C-E-(values['full']-values['point'])
  p['reinstate']=A+values['full']
  p['reverse']=C+values['full']
  p['strong']=C-2*values['full']
  p['preference_prior']=A+.6*E-.6*values['point']
  p['low_dispersion']=A+.5*(C-A)-(values['full']-values['dispersion'])*.5
  data[sd]=(z,p)
 sign_report(tag,HERE,data,'full_centre',dict(source=CODE,earlier=PINS[tag]),ledger,
      ['aligned_independent','aligned_both_conditional','uncentred','exchange_centre','exchange_mixed'])
 out=HERE/'report'/tag
 s={r['method']:r for r in csv.DictReader((out/'summary.tsv').open(),delimiter='\t')}
 for k in s:
  if k.endswith('_centre'):assert abs(float(s[k]['within_drug'])-float(s['aligned_both_conditional']['within_drug']))<1.e-9

def run(tag):
 global DATA,V,AXES,CODE
 DATA=read(tag)
 V,AXES=views(tag,BASIC+['linked','meta']+CHEM)
 CODE={p:sha(ROOT/p)for p in ('base20.py','series20.py','location20.py','LOCATION.md','score20.py')}
 tasks=[(tag,sd,c)for sd in SEEDS for c in range(16)]
 first=compute(tasks[0])
 with ProcessPoolExecutor(max_workers=min(THREADS,18),mp_context=mp.get_context('fork'))as pool:
  ledger=[first]+list(pool.map(compute,tasks[1:]))
 assemble(tag,ledger)
if __name__=='__main__':
 with threadpool_limits(1):
  for tag in sys.argv[1:]:run(tag)
