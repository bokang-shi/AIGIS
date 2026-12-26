"""Query specificity under an independent, time-lagged chemical reference.

The first five out-of-time forecasts use the same one-seed teacher recipe.
The preceding historical offer panel supplies 2,048 reference molecules.
No comparison uses a mean, variance, reference search or quantile of
the evaluated compounds. A separate consumer reads development outcomes.
"""
from horizon_history18 import *
from horizon_forward18 import choose
from horizon_mix18 import SPEC
from torch.nn import functional as tf
STEPS=DATES[3:]
COLUMNS=('occurrence','sign','metadata','fluctuation','recognition','surprisal')
def prior(g):
 ref={}
 values=[]
 for task in ('event','active'):
  label=g.date+'_'+task
  j=R/'remote/publication/journal'/('time_estimate_'+label+'.json')
  rec=load(j);file='publication/results/timeline/forecast_'+label+'.npz'
  assert max(rec['trained'])<g.date and rec['code']==sha(Path(__file__).with_name('time_model18.py'))
  f=R/'remote'/file;assert sha(f)==rec['files'][file]
  z=read(f,'risk','closed_combined');assert np.array_equal(z['risk'],g.risk)
  ref[label]=sha(j)
  values.append(torch.as_tensor(z['closed_combined'][g.risk],device=g.dev))
 x=.6*values[0]+.4*values[1]
 return x-x.mean(),ref
def inputs(g):
 key='horizon_support_'+g.date if g.date!=FINAL else 'horizon_support_offaxis'
 y=asset(key,'molecular.npz' if g.date!=FINAL else 'offaxis.npz','origin','ids','x')
 if g.date!=FINAL:
  # Conditional benchmark on genuinely first-study episodes. The binary
  # inclusion mask alone cannot identify a specific candidate or its sign.
  t=asset('horizon_historical_'+g.date,'episodes.npz','novel','queries')
  assert np.array_equal(t['queries'],y['origin'])
  ix=np.flatnonzero(t['novel']);latent=mmap(D/'molecule.npy',OLDVEC)[y['origin'][ix]]
 else:
  ix=np.arange(len(y['origin']));assert np.array_equal(ix,y['origin'])
  f=I/'evaluation/offaxis_features.npz'
  assert sha(f)==manifest(key)['meta']['vector']
  latent=read(f,'molecule')['molecule']
 return prep(g,y['x'][ix],y['ids'][ix],latent),ix,y['origin'][ix]
def lag(g):
 prev=DATES[DATES.index(g.date)-1]
 key='horizon_support_'+prev
 d=asset(key,'molecular.npz','origin','ids','x')
 ix=np.random.default_rng(51939).choice(len(d['origin']),2048,replace=False)
 q=d['origin'][ix]
 ref=asset('horizon_historical_'+g.date,'early.npz','donors')
 # All reference molecules have a historical measurement by this cutoff.
 assert np.isin(q,ref['donors']).all()
 return prep(g,d['x'][ix],d['ids'][ix],mmap(D/'molecule.npy',OLDVEC)[q]),q,pins()[key]
def networks(g):
 nets={};proof={}
 for k,e in SPEC.items():
  net,h=trained(options(g.date,k,DEFAULT),e,g.dev)
  nets[k]=(net,net.state(g));proof[k]=h
 return nets,proof
def logits(g,nets,rows,idx):
 for k,(net,state)in nets.items():
  q,s,u=net(g,*unpack(rows,idx),state=state)
  yield k,(q,s,u)
def summary(g,nets,background):
 out={}
 for i in range(0,len(background['ids']),96):
  idx=slice(i,i+96)
  for k,(q,s,u)in logits(g,nets,background,idx):
   d=q-u
   h=torch.stack([d.sum(0),d.square().sum(0),s.sum(0),s.square().sum(0),q.softmax(1).sum(0)])
   if k not in out:out[k]=h
   else:out[k]+=h
 for k,h in out.items():
  x,xx,y,yy,b=(h/len(background['ids']))
  out[k]=torch.stack([x,(xx-x.square()).clamp_min(.0).sqrt(),y,(yy-y.square()).clamp_min(.0).sqrt(),
                      (b*len(g.target)+.005).log()])
 return out
def surfaces(g,rows,idx,prior,nets,control):
 # Compare with where the same receptor would fall for unrelated molecules.
 features={};scores={}
 weights=dict(activity=.26,align=.26,contrast=.13,graph=.20,biological=.15)
 for k,(q,s,u)in logits(g,nets,rows,idx):
  a,b,c,d,p=control[k]
  z=q-u-a;surprise=q.log_softmax(1)+math.log(q.size(1))-p
  confirm=s-c
  weights0=dict(occurrence=q,sign=s,metadata=u,fluctuation=z/(b+.40),
                recognition=confirm/(d+.32),surprisal=surprise)
  for kind,v in weights0.items():
   features[k+'_'+kind]=v
   scores[kind]=scores.get(kind,0.)+weights[k]*v
  for kind,v in (('residual',z),('specific',q-.73*p),('deviation',confirm)):
   scores[kind]=scores.get(kind,0.)+weights[k]*v
 c=prior[None].expand_as(q)
 q=scores['occurrence'];s=scores['sign'];u=scores['metadata']
 features.update(scores);features['clock']=c
 r=scores['residual'];b=scores['fluctuation'];m=scores['specific'];v=scores['recognition']
 arms=dict(original=q,adjusted=q+tf.logsigmoid(s)-.2*u+.38*c,excess=m,calendar=m+.6*c,
     enrichment=r+.45*c,standard=b+.5*c,
     contrasted=.56*r+.28*m+.36*b+.64*c+.12*v,
     odds=.60*scores['surprisal']+.40*r+.55*c,
     weighted=.64*q+.36*m+.24*b+.28*c+.23*tf.logsigmoid(s),
     response=.43*b+.55*m+.48*c+.50*tf.logsigmoid(s)+.21*v)
 # All coefficients are frozen before reading subsequent outcomes.
 return features,arms
def slate(arms,k):
 # Round-robin admitting competitors from distinct causal hypotheses.
 selected=[arms[s][:,:k]for s in ('original','calendar','standard','weighted','adjusted','contrasted')]
 pool=torch.stack(selected,2).flatten(1)
 reach=pool.max().item()+1
 pos=torch.arange(pool.size(1),device=pool.device)[None].expand_as(pool)
 first=pos.new_full((len(pool),reach),pool.size(1))
 first.scatter_reduce_(1,pool,pos,'amin')
 order=choose(-first.float(),k);assert (first.gather(1,order)<pool.size(1)).all()
 return order
def link_features(g,rows,idx,targets):
 # Eight independent structural and biological edge views. Contrast
 # over-represented historical hubs with sparse local structure.
 x=rows['x'][idx];address=rows['ids'][idx]
 anchor=10*x[:,:,8]+x[:,:,13].clamp_min(.0005).log()-.38*x[:,:,0]
 direction=1.3*(x[:,:,11]-x[:,:,12])+.74*(x[:,:,14]-.5)
 out={}
 chosen=address[:,:20];weight=anchor[:,:20].softmax(1)
 strong=(anchor[:,:20]+direction[:,:20]).softmax(1)
 for j,name in enumerate(CHANNELS):
  edge=g.edges[j][chosen[:,:,None],targets[:,None,:]].float()
  mu=g.mean[j][targets]
  a=(weight[:,:,None]*edge).sum(1)
  out[name+'_peak']=edge.amax(1)
  out[name+'_observed']=a
  out[name+'_bias']=(a+.008).log()-(mu+.008).log()
  out[name+'_polarity']=((strong-weight)[:,:,None]*edge).sum(1)
 return out
@torch.inference_mode()
def capture(g,probe):
 tag='horizon_counter_'+g.date
 if not probe and (J/(tag+'.json')).exists():verified(tag);return
 nets,models=networks(g);clock,source=prior(g)
 hist,q0,lag_source=lag(g);control=summary(g,nets,hist)
 rows,ix,origin=inputs(g)
 assert not np.intersect1d(q0,origin).size or g.date==FINAL
 limit=93 if probe else len(ix)
 outputs={};x=None;columns=None
 for start in range(0,limit,96):
  idx=slice(start,min(limit,start+96));feats,arms=surfaces(g,rows,idx,clock,nets,control)
  order={k:choose(x,184)for k,x in arms.items()}
  pool=slate(order,184)
  order['diverse']=pool
  for k,v in order.items():outputs.setdefault(k,[]).append(g.target[v].short().cpu().numpy())
  raw={k:u.gather(1,pool)for k,u in feats.items()}
  raw.update(link_features(g,rows,idx,pool))
  for k,u in arms.items():
   z=u.gather(1,pool)
   raw['gap_'+k]=z-z.amax(1,keepdims=True)
  if columns is None:
   columns=list(raw);x=np.empty((limit,184,len(columns)),dtype='f2')
  assert columns==list(raw)
  x[idx]=torch.stack(list(raw.values()),2).half().cpu().numpy()
  if start==0:
   stamp(g.date,limit,len(columns),round(x.nbytes/2**20,2))
   tests=torch.tensor([1,3,1,0,17],device=g.dev)
   check,secondary=surfaces(g,rows,tests,clock,nets,control)
   for k,v in secondary.items():
    assert torch.allclose(v,arms[k][tests],rtol=0,atol=.003)
    assert torch.equal(choose(v,10),order[k][tests,:10])
  if start%1440==0:stamp(g.date,start,torch.cuda.max_memory_allocated()/2**20)
 if probe:return
 assert np.isfinite(x).all()
 dest=O/'first_study'/g.date
 f=dest/'orders.npz';save(f,origin=origin,ix=ix,**{k:np.concatenate(y)for k,y in outputs.items()})
 d=dest/'features.npz';save(d,columns=np.array(columns),x=x)
 b=dest/'reference.npz';save(b,sources=q0,clock=clock.cpu().numpy(),**{k:z.cpu().numpy()for k,z in control.items()})
 done(tag,[f,d,b],axis=REV,lag_source=lag_source,lag_n=len(q0),models=models,forecast=source,
   input=sha(Path(__file__)),n=len(ix),width=len(columns),source=sha(Path(__file__).with_name('horizon_sources18.json')))
def main():
 setup();p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true');p.add_argument('--windows',nargs='+',choices=STEPS)
 args=p.parse_args()
 for date in args.windows or STEPS:
  g=build(date)
  capture(g,args.probe);del g;gc.collect()
if __name__=='__main__':main()

