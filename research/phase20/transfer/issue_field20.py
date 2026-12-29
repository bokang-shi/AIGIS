"""Seal the new chronology experiment, then independently challenge a previous protected list."""
from fit_field20 import *
def read_prior(meta):
 folder=OLDER/'workstation/transfer/temporal_adapter_a'
 card=io.pin(folder/'guarded.json',GUARDED)
 assert card['earlier']==REG and card['axis']==io.AXIS and card['blind_alias_hold']
 fields=['base','sequence','calendar','molecules','publication_entry','molecule_entry']
 with np.load(io.verified(folder/'guarded.npz',card['packet']))as f:
  io.equal(f['row'],meta.row[FIRST:],'previous chronology')
  io.equal(f['alerts'],meta.exclude[FIRST:],'guarded identities')
  historical={k:f[k] for k in fields}
 for k,z in historical.items():
  assert io.sig(z)==card['report'][k]['hash']
  io.equal(z[meta.exclude[FIRST:]],historical['base'][meta.exclude[FIRST:]],'frozen alerts')
 return historical
def integrate(prior,roster,score,mask,known,weight,keep=1,cap=1,extra_only=False):
 # Add score corroboration on supported targets and allow at most 'cap' new
 # proposals. Never move an unsupported rank or a vetoed molecule.
 n=len(prior);u=np.arange(n)[:,None];k=np.arange(10)[None,:]
 assert roster.shape==score.shape==(n,BUDGET)
 q=softmax(score/.90,axis=1)
 r=roster[:,:,None]==prior[:,None,:]
 present=r.any(2)
 aggregate=(r*q[:,:,None]).sum(1)
 old=(1.+k)**-1.65+weight*aggregate
 allowed=(k>=keep)&known[prior]&~mask[:,None]
 old=np.where(allowed,old,-1.e4)
 outside=np.where(present,-1.e4,q)
 newids=top(outside,cap)
 additions=roster[u,newids]
 values=np.where(mask[:,None],-1.e4,weight*outside[u,newids])
 together=np.column_stack([prior,additions])
 select=top(np.column_stack([old,values]),10)
 slots=np.cumsum(allowed.astype('i4'),1)-1
 chosen=together[u,select]
 update=np.where(allowed,chosen[u,slots.clip(0)],prior)
 if extra_only:
  # Preserve the first nine, even if one of them receives less support.
  assert keep==9
 assert np.all(np.diff(np.sort(update,1),axis=1)>0)
 np.testing.assert_array_equal(update[~allowed],prior[~allowed])
 assert np.all((~(update[:,:,None]==prior[:,None,:]).any(2)).sum(1)<=cap)
 return update
def rank(x,ids):
 return np.take_along_axis(ids,top(x,10),1)
def run():
 m,_=load();p=read_prior(m);known=np.zeros(20429,dtype=bool);known[m.targets]=True
 veto=m.exclude[FIRST:];src=DST/'trained.json';models=read(src)
 assert models['config']==provenance() and len(models['records'])==len(SEEDS)*len(STUDY)
 orders={};nominees={};training={};results={}
 for arm in STUDY:
  values=[]
  for seed in SEEDS:
   w,r,card=path(arm,seed)
   note=io.pin(card,models['records'][f'{arm}_{seed}'])
   assert note['config']['plan']==models['config'] and len(note['loss'])==STEPS and not note['outcomes_2025']
   io.verified(w,note['weights'])
   a=io.npfile(io.verified(r,note['values']),'ids scores rows')
   io.equal(a.rows,m.row[FIRST:],'application')
   if not values:axis=m.targets[a.ids].astype('i2')
   io.equal(m.targets[a.ids],axis,'shared menu')
   assert np.isfinite(a.scores).all()and a.scores.shape==(AFTER,BUDGET,4)
   code=arm+'__'+str(seed)
   orders[code]=rank(a.scores[:,:,0],axis)
   values.append(a.scores)
   training[code]=dict(arm=arm,seed=seed,first=note['loss'][0],last=note['loss'][-1],check=max(note['checks']),
            wall=note['seconds'],model=note['weights'],score=note['values'])
  nominees[arm]=axis
  v=np.mean(values,axis=0)
  results[arm]=v
  orders[arm]=rank(v[:,:,0],axis)
  if ARMS[arm][0]:
   orders[arm+'__active']=rank(v[:,:,1],axis)
   orders[arm+'__factor']=rank(v[:,:,2],axis)
  for k,weight,keep,cap in [('last',.70,9,1),('move',.70,1,1),('search',1.5,1,3),('lead',2.4,0,3)]:
   orders['integrated__'+arm+'__'+k]=integrate(p['molecule_entry'],axis,v[:,:,0],veto,known,weight,keep,cap,k=='last')
 # Mixtures score a union using calibrated conditional mass and strict zeros
 # for omitted targets. Ranks at a tie use integer receptor order.
 for label,arms in [('consensus',['full','chemical','positive_graph','positive']),
                    ('contexts',['full','global','annotation','segments']),
                    ('structural',['global','segments']),('direct',['chemical','positive'])]:
  q=np.arange(AFTER)[:,None];mat=np.zeros((AFTER,N),'f')
  for name in arms:
   index=np.searchsorted(m.targets,nominees[name])
   mat[q,index]+=softmax(results[name][:,:,0],axis=1)/len(arms)
  ids=np.argpartition(-mat,47,axis=1)[:,:48]
  ids.sort(1);ids=ids[q,top(mat[q,ids],48)]
  v=np.log(mat[q,ids].clip(1.e-14))
  choices=m.targets[ids].astype('i2')
  nominees[label]=choices;orders[label]=choices[:,:10]
  for k,weight,keep,cap in [('last',.70,9,1),('move',.70,1,1),('search',1.5,1,3),('lead',2.4,0,3)]:
   orders['integrated__'+label+'__'+k]=integrate(p['molecule_entry'],choices,v,veto,known,weight,keep,cap,k=='last')
 for k,x in orders.items():
  assert x.shape==(AFTER,10)and np.all(np.diff(np.sort(x,1),axis=1)>0)
  if not k.startswith('integrated__'):assert known[x].all()
 for k,x in p.items():orders['reference__'+k]=x
 # Save constituent outputs for subsequent frozen integration. No raw public
 # values or privileged molecule identifiers are required to predict.
 decision=io.store(DST/'decisions.npz',**{k:z.astype('i2')for k,z in orders.items()})
 choices=io.store(DST/'nominees.npz',**nominees)
 h=io.note(DST/'issued.json',dict(source=io.sha(Path(__file__)),models=io.sha(src),config=models['config'],
    arms=training,queries=io.sig(m.row[FIRST:]),guarded=GUARDED,orders=decision,nominees=choices,outcomes_2025=False))
 io.say('SEALED',len(orders),len(nominees),h)
if __name__=='__main__':
 with threadpool_limits(1):run()
