"""Build a new 48-target proposal list. No earlier ranks, sequence scores or query outcomes."""
from scales20 import *
from scipy.special import softmax
from scipy import sparse
import gc
# Chem-only and full signed. Two active-only fits, six biological interventions,
# and a chronological contrast. Inputs under every arm are constructed anew.
ARMS={
 'positive':(False,'none','annual'), 'chemical':(True,'none','annual'),
 'positive_graph':(False,'all','annual'),'full':(True,'all','annual'),
 'permuted':(True,'permuted','annual'),'global':(True,'sequence','annual'),
 'segments':(True,'regions','annual'),'alternative':(True,'random','annual'),
 'annotation':(True,'function','annual'),'past':(True,'all','historical'),
 'scrambled':(True,'all','scramble'),'sham':(True,'isometry','annual')}
STUDY=tuple(ARMS)
BUDGET=48
K=12
BATCH=80
def schema():
 return dict(arm={k:list(v) for k,v in ARMS.items()},count=BUDGET,neighbours=K,
     input=io.sha(DST/'receipt.json'),files={f:io.sha(HERE/f)for f in
           ['cxcontract19.py','scales20.py','select_field20.py','FIELD.md']})
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-6)
def geometry(a,support):
 rng=np.random.default_rng(561107)
 z=a.token.astype('f');assert z.shape[:2]==(N,16)
 raw={}
 for key,start,end in [('sequence',0,4),('function',4,8),('regions',8,12),('random',12,16)]:
  # Center each token using only the fixed eligible receptor set.
  x=z[:,start:end].copy();mask=a.live[:,start:end].astype('f')
  x-=x.sum(0)[None]/np.maximum(mask.sum(0),1.)[None,:,None]
  x*=mask[:,:,None]
  x=unit(x.reshape(N,-1));raw[key]=x@x.T
 raw['all']=.56*raw['sequence']+.25*raw['function']+.19*raw['regions']
 permutation=np.arange(N)
 order=np.lexsort((rng.random(N),support))
 for subset in np.array_split(order,40):
  vec=rng.permutation(subset)
  permutation[vec]=np.roll(vec,len(vec)//2)
 assert np.all(permutation!=np.arange(N))
 raw['permuted']=raw['all'][permutation][:,permutation]
 # A receptor with comparable chance of appearing in the historical record
 # receives the same neighbourhood density but unrelated assignments.
 rn=np.stack([rng.permutation(np.arange(N))for _ in range(N)])
 free=np.argsort(rn,axis=1);np.fill_diagonal(free,N+1)
 width=np.minimum(45,N-1)
 nearest=np.argsort(free,1)[:,:width]
 sham=np.zeros((N,N),'f')
 w=raw['all'].copy();np.fill_diagonal(w,-1.)
 sham[np.arange(N)[:,None],nearest]=np.sort(w,1)[:,::-1][:,:width]
 raw['isometry']=sham
 links={}
 for key,v in raw.items():
  np.fill_diagonal(v,-10.)
  ix=np.argsort(-v,axis=1,kind='stable')[:,:K].copy()
  strength=np.take_along_axis(v,ix,axis=1).clip(0,1)
  assert np.all(ix!=np.arange(N)[:,None])
  w=softmax(strength*12.,axis=1)*(strength>.015)
  w/=np.maximum(w.sum(1,keepdims=True),1.e-8)
  w*=np.minimum(strength[:,:1]/.22,1.)
  rows=np.repeat(np.arange(N),K)
  matrix=sparse.csr_matrix((w.ravel(),(rows,ix.ravel())),shape=(N,N))
  links[key]=NS(ix=ix,w=w,sim=strength,matrix=matrix)
 return links,permutation
def fields(raw,signed,calendar):
 # Only the positive-similarity, positive-density and active-support fields
 # of the old archive are copied into positive-only proposals.
 d={}
 for j,k in enumerate(CHANNEL):
  if calendar=='historical'and j==2:continue
  cols=(1,6,9)if not signed else (0,1,2,3,4,5,6,7,8,9,10)
  if calendar=='scramble':
   repl={1:11,2:12,6:13,7:14}
   part={f:raw[:,:,j,repl.get(f,f)].astype('f')/2048 for f in cols}
  else:part={f:raw[:,:,j,f].astype('f')/2048 for f in cols}
  def strength(best,mass,tally):
   top=part[best]
   return np.where(top>0,top+.018*np.log1p(part[mass]*5.)-.009*part[tally],0.)
  active=strength(1,6,9)
  # Signed evidence may include a weak near-neighbour and no reported active.
  if signed:
   opportunity=strength(0,5,8)
   weak=strength(2,7,10)
   evidence=np.maximum(.57*active+.43*opportunity,.82*opportunity)
   evidence-=.12*np.maximum(weak-active,0.)*(active>0)
  else:
   opportunity=active;weak=np.zeros_like(active);evidence=active
  d[k]=NS(x=part,score=evidence,active=active,weak=weak,opportunity=opportunity)
 first=.31*d['old'].score+.69*d['wide'].score
 newer=d['recent'].score if 'recent'in d else np.zeros_like(first)
 primary=np.maximum(first,newer)+.14*np.minimum(first,newer)
 positive=np.maximum(d['wide'].active,d['recent'].active)if 'recent'in d else d['wide'].active
 weak=np.maximum(d['wide'].weak,d['recent'].weak)if 'recent'in d else d['wide'].weak
 opp=np.maximum(d['wide'].opportunity,d['recent'].opportunity)if 'recent'in d else d['wide'].opportunity
 # Chemistry-only recent champions have a separate route to competition.
 return NS(details=d,strength=primary,old=first,recent=newer,positive=positive,weak=weak,opportunity=opp)
def blend(x,network):
 # Measures a weighted soft maximum of exceptionally strong chemical witnesses
 # from other receptors. Compare with a support-dependent local baseline.
 a=np.exp(22.*(x-.45))
 return np.log1p((network.matrix@a.T).T)*.04545454545
def top(x,k):
 # Secondary key is the ascending, pre-existing eligible receptor position.
 return np.argsort(-x,axis=1,kind='stable')[:,:k].astype('i2')
def nominate(c,g):
 n=len(c.strength);q=np.arange(n)[:,None]
 prior=c.strength.copy()
 lead=top(prior,26)
 prior[q,lead]=-100.
 # Use direct rank after updated signals to retain identical direct finalists.
 fresh=top(np.where(prior<0,-100.,.56*prior+.44*c.recent),6)
 prior[q,fresh]=-100.
 pool=NS()
 if g is not None:
  pool.hot=blend(c.strength,g)
  pool.pos=blend(c.positive,g)
  pool.average=(g.matrix@c.strength.T).T
  pool.weak=blend(c.weak,g)
  prior=prior+.49*pool.hot+.18*pool.pos+.18*pool.average
 tail=top(prior,16)
 ids=np.column_stack((lead,fresh,tail))
 assert np.all(np.diff(np.sort(ids,1),1,1)>0) and ids.shape==(n,BUDGET)
 return ids,pool
def selected(raw,signed,channel,timing,graphs):
 x=fields(raw,signed,timing);g=graphs.get(channel)
 assert (g is None)==(channel=='none')
 ids,pool=nominate(x,g)
 q=np.arange(len(ids))[:,None]
 cols=[];names=[]
 def add(name,value):
  assert value.shape==ids.shape
  cols.append(value.astype('f'));names.append(name)
 def take(name,array):
  v=array[q,ids];add(name,v)
 def contrast(name,array):
  v=array[q,ids];add(name,v)
  add(name+'_diff',v-array.max(1,keepdims=True))
  add(name+'_local',np.log1p((v[:,:,None]<v[:,None,:]).sum(2)))
  add(name+'_relative',(v-array.mean(1,keepdims=True))/(.05+array.std(1,keepdims=True)))
 for nm,p in x.details.items():
  for j,col in p.x.items():take(nm+'_'+str(j),col)
  contrast(nm+'_response',p.score)
 for name in ['strength','positive','opportunity','weak']:
  if name in ('opportunity','weak')and not signed:continue
  contrast(name,getattr(x,name))
 if 'recent'in x.details:
  take('consistent',np.minimum(x.old,x.recent));take('difference',x.recent-x.old)
  take('flag',np.logical_and(x.old>0,x.recent>0))
 if signed:take('signmargin',x.positive-x.weak)
 if g is not None:
  add('affinity',g.sim[ids,0])
  add('depth',g.w[ids].sum(-1))
  add('closeness',g.sim[ids].mean(-1))
  add('dispersion',(g.w[ids]**2).sum(-1))
  for nm in ['hot','pos','average']+(['weak'] if signed else []):
   w=getattr(pool,nm);take('near_'+nm,w)
   take('beyond_'+nm,x.strength-w)
   take('multiply_'+nm,x.strength*w)
  for name in ['strength','positive','old']+(['recent'] if 'recent'in x.details else [])+(['weak']if signed else []):
   u=getattr(x,name)
   v=u[q,ids];nn=u[q[:,:,None],g.ix[ids]]
   diff=v[:,:,None]-nn
   add(name+'_beats',((diff>0)*g.w[ids]).sum(2))
   add(name+'_other',np.max(nn*(g.sim[ids]>.015),axis=2))
   add(name+'_ahead',np.sum(np.maximum(diff,0.)*g.w[ids],axis=2))
   add(name+'_behind',np.sum(np.maximum(-diff,0.)*g.w[ids],axis=2))
   add(name+'_support',np.sum((nn>.43)*g.w[ids],axis=2))
 mat=np.stack(cols,2)
 assert len(set(names))==len(names) and np.isfinite(mat).all()
 return ids,mat.astype('f2'),names
def files(k,tag):
 name=f'menu_{k}_{tag}'
 return FAST/(name+'.npy'),DST/(name+'.npz'),DST/(name+'.json')
def make_menu(pair):
 k,tag=pair
 setting=ARMS[tag]
 target,positions,card=files(k,tag)
 current=info
 if card.exists() and target.exists() and positions.exists():
  note=read(card)
  assert note['spec']==current and note['slot']==k and note['arm']==tag
  io.verified(target,note['features']);io.verified(positions,note['ids'])
  return io.sha(card)
 x,ix=pool[k];size=len(ix)
 clock=time.time();keep=np.empty((size,BUDGET),'i2')
 temporary=io.partial(target)
 for i in range(0,size,BATCH):
  loc=slice(i,i+BATCH)
  ids,val,names=selected(x[loc],*setting,links)
  if not i:
   out=np.lib.format.open_memmap(temporary,'w+',dtype='f2',shape=(size,BUDGET,len(names)))
   # Cohort composition must not alter nominees.
   for j in (0,2):
    a,b,n=selected(x[j:j+1],*setting,links);assert names==n
    np.testing.assert_array_equal(ids[j],a[0])
    np.testing.assert_allclose(val[j].astype('f'),b[0].astype('f'),atol=.003,rtol=.001)
  assert len(names)==out.shape[-1]
  keep[loc]=ids;out[loc]=val
 out.flush();del out
 temporary.replace(target)
 sig=io.store(positions,ix=ix,ids=keep)
 receipt=dict(slot=k,spec=current,arm=tag,features=io.sha(target),ids=sig,names=names,uses_outcomes=False)
 dg=io.note(card,receipt)
 io.say('ISSUED',k,tag,len(names),round(time.time()-clock,1))
 return dg
def main():
 global pool,links,info
 info=schema()
 meta,card=load()
 assert not card['has_2025_outcomes']
 # The frozen proposal code consumes no outcomes. Only the axis, molecular profiles
 # and protein views enter the workers below.
 pool={k:view(k,meta,card)for k in range(12)}
 v=pool[0][0];support=v[0,:,1,9]
 assert np.all(v[:2,:,1,9]==support)
 links,perm=geometry(meta,support)
 del meta
 dg=io.store(DST/'graphs.npz',permutation=perm,**{k+'_'+f:getattr(v,f)for k,v in links.items()for f in ('ix','w','sim')})
 test=v[:2].copy()
 for tag in ('positive','positive_graph'):
  ids,x,_=selected(test,*ARMS[tag],links)
  xtra=test.copy();xtra[:,:,:,[0,2,3,4,5,7,8,10,11,12,13,14]]=0
  ids2,y,_=selected(xtra,*ARMS[tag],links)
  np.testing.assert_array_equal(ids,ids2);np.testing.assert_array_equal(x,y)
 jobs=[(k,tag)for tag in STUDY for k in range(12)]
 io.say('START',len(jobs),THREADS)
 with ProcessPoolExecutor(max_workers=min(THREADS,24),mp_context=mp.get_context('fork'))as executor:
  outputs=list(executor.map(make_menu,jobs))
 output=io.note(DST/'menus.json',dict(spec=info,graphs=dg,records={f'{k}_{arm}':dg0 for (k,arm),dg0 in zip(jobs,outputs)}))
 io.say('SEALED',output)
if __name__=='__main__':
 with threadpool_limits(1):main()
