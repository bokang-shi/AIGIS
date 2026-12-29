"""Conformer stability, protein environment and crossed conditional preference."""
from base20 import *
import gallery20 as gallery
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy import sparse
from types import SimpleNamespace as NS
import multiprocessing as mp
TAG='bindingdb'
PROJECTION='d006ff038d321ef0d66c5e70b640fe0c969ab3d57de2cacd566185bafc205168'
PREVIOUS='c44e696fe2fc70eb28b613a46b4ae2c14dc56a304556c383c6dcd9851319ffea'
OUT=RUN/'shape_a'
MODELS=Path(os.environ['XX'])/'models/crossed/shape_a'
CENTRES=288
SEEDS_LOCAL=(7171,8779)
SOURCES=['shape20.py','GEOMETRY.md','gallery20.py','base20.py','score20.py']
PRIOR=['initial','reference','midpoint','aligned_independent','bank_integrated','wide','protected_mix',
       'conditional_mixture','bank_aligned']
def load():
 manifest=gallery.record(gallery.META/'verified.json',PROJECTION)
 for key,h in manifest['program'].items():gallery.verified(ROOT/key,h)
 assert manifest['valid']==7472 and manifest['paired']==7470 and manifest['aligned']==1230
 inputs={}
 for k,s in manifest['assets'].items():
  p=gallery.verified(gallery.RAM/(k+'.npy'),s['sha'])
  inputs[k]=np.load(p,allow_pickle=False,mmap_mode='r')
  assert list(inputs[k].shape)==s['shape']
 record=RUN/'integration_a/report'/TAG
 old=gallery.record(record/'verified.json',PREVIOUS)
 assert old['tag']==TAG and len(old['models'])==96
 frame=array(gallery.verified(record/'forecasts.npz',old['files']['forecasts.npz']))
 data={}
 for seed in SEEDS:
  z=pack(TAG,seed)
  assert manifest['inputs']['rows']==digest(z['drug']) and manifest['inputs']['proteins']==digest(z['t'])
  np.testing.assert_array_equal(z['fold'],frame['fold'+str(seed)])
  p=dict(zip(frame['names'].tolist(),frame[str(seed)].T,strict=True))
  data[seed]=z,{k:p[k]for k in PRIOR}
 return NS(**inputs),data

def normal(x):
 return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-7)
def features(x,fit,available):
 # Column scaling and location are defined by observed training entities.
 rows=x[fit[available[fit]]].astype('f')
 assert len(rows)>60
 u=rows.mean(0);scale=rows.std(0)
 w=normal((x.astype('f')-u)/(scale+.2*np.mean(scale)+1.e-7))
 w[~available]=0
 return w
def profile(h,land):
 k=(h@h[land].T).clip(-1.,1.)
 return normal(k+1.25*np.square(np.maximum(k,0.)))
def stable(view,start,other,fit,available):
 obs=fit[available[fit]]
 noise=(start[obs].astype('d')-other[obs])*.5
 noise-=noise.mean(0)
 cov=noise.T@noise/len(obs)
 # Stable axes have larger relative weight. Entirely degenerate views have
 # zero displacement and receive no fictitious chemical alignment.
 scale=max(float(cov.trace())/len(cov),1.e-8)
 root=np.linalg.cholesky(cov/scale+np.eye(len(cov))*.65)
 centre=view[obs].mean(0)
 rep=normal(solve_triangular(root,(view-centre).T,lower=True,check_finite=False).T.astype('f'))
 rep[~available]=0
 return rep
def chemicals(fit,land,rng):
 x=BANK.molecular;valid=BANK.valid;pair=BANK.paired
 values={}
 def push(name,h):values[name]=values.get(name,0.)+profile(h,land)
 for k in (1,2,3):
  plane=x[:,0,k];first=x[:,1,k];second=x[:,2,k];exchanged=x[:,3,k]
  pooled=(first+second)*.5
  for name,m in [('flat',plane),('first',first),('second',second),('mean',pooled),('shuffle',exchanged)]:
   push(name,features(m,fit,valid))
  push('detail',stable(pooled-plane,first,second,fit,pair))
  push('false',stable(exchanged-plane,first,second,fit,pair))
  push('naive',features(pooled-plane,fit,pair))
 v={k:normal(x0) for k,x0 in values.items()}
 source=np.arange(len(valid))
 observed=fit[pair[fit]]
 source[observed]=rng.permutation(observed)
 # Exchange both training-side indices of the residual kernel. Held keys
 # retain their own representations against the newly assigned landmarks.
 delta=0.
 for k in (1,2,3):
  m,n=x[:,1,k],x[:,2,k]
  delta+=profile(stable((m+n)*.5-x[:,0,k],m,n,fit,pair)[source],land)
 pc=normal(delta)
 raw=normal(v['flat']*.43+v['mean']*.57)
 v.update(fusion=raw,shape=normal(raw+.48*v['detail']),decoy=normal(raw+.48*v['false']),
          displacement=normal(raw+.48*v['naive']),relocated=normal(raw+.48*pc))
 return v,source
def receptors(fit,land,rng):
 u=BANK.struct
 def mix(a,valid):
  return normal(sum(profile(features(a[:,k],fit,valid),land) for k in (1,2,3)))
 common=mix(BANK.t5,np.ones(len(u),bool))
 a={'sequence':common}
 for j,key in enumerate(['combined','masked','permuted']):
  a[key]=normal(common+mix(u[:,j],BANK.available))
 ids=np.arange(len(u))
 live=fit[BANK.available[fit]]
 ids[live]=rng.permutation(live)
 a['moved']=normal(sum(profile(features(BANK.t5[:,k],fit,np.ones(len(u),bool))[ids],land)+
             profile(features(u[:,0,k],fit,BANK.available)[ids],land)for k in (1,2,3)))
 return a,ids
def differences(code):
 _,loc,count=np.unique(code,return_inverse=True,return_counts=True)
 group=loc.ravel();n=count[group]
 weights=np.where(n>1,np.minimum(1.,6./n),0.)
 # Sum w_i (r_i - r_bar)^2 equals the within-panel average squared
 # difference up to a fixed factor. No comparison spans partners.
 rows=sparse.csr_matrix((1./n,(group,np.arange(len(group)))),shape=(len(count),len(group)))
 return NS(group=group,rows=rows,w=weights)
def contrast(z,cluster):
 return (z-(cluster.rows@z)[cluster.group])*cluster.w[:,None]
def estimate(f,y,g,k,reg=3.2):
 # X standardisation uses the training bank only. The score is in local
 # log-odds units around its training baseline, without probability claims.
 mult=len(y);u=float(y.mean());p=(y-u)/(u*(1-u))
 mu=f[:mult].mean(0,dtype='d')
 x=f[:mult].astype('d')-mu
 a=np.column_stack([x,p])
 dc=contrast(a,g);tc=contrast(a,k)
 # Three predeclared losses. Contrast weight caps limit domination by large panels.
 q=x.T@a
 dg=x.T@dc;dt=x.T@tc
 weights=[];audit=[]
 for b,c in [(0.,0.),(.68,.42),(3.5,1.2)]:
  m=q+b*dg+c*dt
  h=m[:,:-1]+np.eye(len(m))*reg*(1.+.12*(b+c))
  target=m[:,-1]
  w=cho_solve(cho_factor(h),target)
  err=np.max(np.abs(h@w-target))
  assert np.isfinite(w).all() and err<1.e-5,err
  weights.append(w);audit.append(float(err))
 coefficients=np.stack(weights,axis=1)
 return (f[mult:]-mu)@coefficients,coefficients,mu,max(audit)
def design(x,t):
 # A paired landmark is always one observation of the eligible training set.
 prod=normal(x*t)
 return np.column_stack([.8*x,.64*t,1.34*prod])
def run_replica(z,i,j,rng):
 both=np.r_[i,j]
 centres=rng.choice(i,CENTRES,replace=False)
 assert np.isin(centres,i).all()
 d=z['drug'];t=z['t'];a=np.unique(d[i]);b=np.unique(t[i])
 molecules,reshuffle=chemicals(a,d[centres],rng)
 sites,shuffle=receptors(b,t[centres],rng)
 scores={};params=dict(centres=centres,chemicals=reshuffle,proteins=shuffle)
 y=z['y'][i].astype('d');g=differences(d[i]);k=differences(t[i]);err=0.
 tests=[(v,'combined',v)for v in ('flat','mean','shuffle','first','second','fusion','shape','decoy','displacement','relocated')]
 tests.extend([('shape',q,q)for q in ('masked','permuted','sequence','moved')])
 measures=d[both];entities=t[both]
 for m,p,name in tests:
  x=molecules[m][measures]
  u=sites[p][entities]
  inputs=design(x,u)
  vals,w,mu,error=estimate(inputs,y,g,k)
  err=max(err,error)
  assert np.isfinite(vals).all()
  scores[name]=vals
  params[name+'_beta']=w;params[name+'_centre']=mu
  # The first held score must be reproducible in isolation.
  test=(design(x[len(i):len(i)+1],u[len(i):len(i)+1])-mu)@w
  np.testing.assert_allclose(test[0],vals[0],atol=2.e-6,rtol=1.e-6)
 return scores,params,err
def worker(task):
 seed,c=task
 z,_=DATA[seed]
 i,j=cut(z['fold'],c);disjoint(z,i,j)
 start=time.monotonic();name=f'{seed}_{c:02d}'
 prior=OUT/'blocks'/(name+'.npz');fit=MODELS/(name+'.npz')
 card=prior.with_suffix('.json')
 spec=dict(seed=seed,cell=c,bank=digest(i),held=digest(j),label=digest(z['y'][i]),
           runs=list(SEEDS_LOCAL),code=CODE,projection=PROJECTION,previous=PREVIOUS,centres=CENTRES)
 if card.is_file():
  receipt=get(card);assert receipt['spec']==spec
  gallery.verified(prior,receipt['forecast']);gallery.verified(fit,receipt['model'])
  return receipt
 outcome={};co={};records=[]
 for slot,start_seed in enumerate(SEEDS_LOCAL):
  rng=np.random.default_rng(start_seed+seed*127+43*c)
  a,v,error=run_replica(z,i,j,rng)
  assert len(a)==14 and abs(error)<1.e-5
  for tag,s in a.items():
   for k,style in enumerate(['absolute','mixed','within']):
    outcome[f'{slot}_{tag}_{style}']=s[:,k]
  for tag,s in v.items():co[f'{slot}_{tag}']=s
  records.append(error)
 save(prior,i=i,j=j,keys=np.array(list(outcome)),values=np.column_stack(list(outcome.values())))
 save(fit,**co)
 p=dict(key=name,spec=spec,forecast=sha(prior),model=sha(fit),largest=max(records),
        fits=len(outcome),seconds=time.monotonic()-start)
 write(card,p);log('FITTED',name,len(outcome),round(p['seconds'],1),max(records))
 return p
def aggregate(ledger):
 packet={r['key']:r for r in ledger};assert len(packet)==96
 issued={}
 for seed,(z,older)in DATA.items():
  cols={}
  for c in range(16):
   i,j=cut(z['fold'],c);name=f'{seed}_{c:02d}';proof=packet[name]
   d=array(gallery.verified(OUT/'blocks'/(name+'.npz'),proof['forecast']))
   np.testing.assert_array_equal(i,d['i']);np.testing.assert_array_equal(j,d['j'])
   for k,v in zip(d['keys'].tolist(),d['values'].T,strict=True):
    a=cols.setdefault(k,np.full(len(z['y']),np.nan))
    assert np.isnan(a[j]).all()
    a[j]=v
  assert all(np.isfinite(v).all() for v in cols.values())
  def pred(name,style='mixed'):
   return sum(cols[f'{j}_{name}_{style}']for j in range(len(SEEDS_LOCAL)))/len(SEEDS_LOCAL)
  scores=older.copy();base=older['bank_integrated']
  for name in ['flat','mean','shuffle','first','second','fusion','shape','decoy','displacement','relocated','masked','permuted','sequence','moved']:
   s=pred(name);scores['add_'+name]=base+.30*s
   scores['raw_'+name]=s
  joint=pred('shape')
  scores.update(absolute=base+.30*pred('shape','absolute'),within=base+.30*pred('shape','within'),
           restricted=base+.50*(joint-pred('fusion')),induced=base+.50*(joint-pred('flat')),
           only_difference=base+.50*(joint-pred('permuted')),paired_delta=base+.50*(joint-pred('moved')),
           centred=base+.50*(pred('shape','within')-pred('shape','absolute')),
           anchor=older['wide']+.30*joint,granular=older['protected_mix']+.30*joint,
           ranking=older['conditional_mixture']+.30*joint)
  for k in range(len(SEEDS_LOCAL)):scores[f'split_{k}']=base+.30*cols[f'{k}_shape_mixed']
  issued[seed]=(z,scores)
 sign_report(TAG,OUT,issued,'add_shape',CODE,ledger,
     ['bank_integrated','add_flat','add_mean','add_fusion','add_shuffle','add_relocated',
      'add_displacement','add_decoy','add_permuted','add_masked','add_moved','raw_shape'])
def main():
 global DATA,BANK,CODE
 CODE={k:sha(ROOT/k)for k in SOURCES}
 BANK,DATA=load()
 work=[(s,c)for s in SEEDS for c in range(16)]
 with ProcessPoolExecutor(max_workers=min(THREADS,24),mp_context=mp.get_context('fork'))as pool:
  ledger=list(pool.map(worker,work))
 aggregate(ledger)
if __name__=='__main__':
 with threadpool_limits(1):main()
