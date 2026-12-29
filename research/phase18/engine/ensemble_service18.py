"""Optional Phase XVIII research policies over the released predictor.

The parent prepares its own original slate. All supplemental signals are
observed during that call. Nothing is written into the parent or its weights.
"""
from copy import copy
import numpy as np
import semantic_runtime18 as heads
import series_route_api18 as transfer
import temporal_placement18 as placement
import temporal_role_order18 as roles
from portfolio_service18 import Clock
from joint_broad_identity18 import canonical
INDEPENDENT=('protected','explore')
JOINT=('agreement','broad_spare')
def require(ok,why):
 if not ok:raise ValueError(why)
class Mirror:
 def __init__(self,target):
  self.target=target
 def __getattr__(self,k):return getattr(self.target,k)
class Chemistry(Mirror):
 def __init__(self,target):
  super().__init__(target);self.blocks=[]
 def chemistry(self,reference,fp,v):
  ids,x=self.target.chemistry(reference,fp,v)
  self.blocks.append((np.asarray(v,'f').copy(),ids.copy(),x.copy()))
  return ids,x
class Temporal(Mirror):
 def __init__(self,target):
  super().__init__(target);self.data=[]
 def predict(self,*args,**kwargs):
  z=self.target.predict(*args,**kwargs)
  if z['safe'].item():
   self.data.append({k:z[k]for k in ('legacy','supplement','safe','matches','priority','response')})
  return z
class Review(Mirror):
 def __init__(self,target):
  super().__init__(target);self.body=[]
 def rank(self,*args,**kwargs):
  z=self.target.rank(*args,**kwargs)
  self.body.append(dict(z['committee'])['refine'].copy())
  return z
def stack(blocks,n):
 require(len(blocks)==n,'Unaligned role signals')
 return {k:np.concatenate([s[k]for s in blocks])for k in blocks[0]}
def prepare(parent,items):
 a=copy(parent.service);a.direct=copy(a.direct);a.direct.library=copy(a.direct.library)
 m=copy(a.direct.library.model);a.direct.library.model=m
 a.study=Chemistry(a.study);m.temporal=Temporal(m.temporal);m.ranking=Review(m.ranking)
 clock=Clock(m.clock,parent.individual.prior);clock.closed=m.clock.closed;m.clock=clock
 local=copy(parent.individual);local.service=a
 batch,orders,_=local.prepare(items)
 n=len(batch['position'])
 if not n:return dict(batch=batch)
 require(n==len(a.study.blocks)==len(m.ranking.body),'Missing eligible row')
 chem=tuple(np.concatenate(col)for col in zip(*a.study.blocks))
 require(chem[0].shape==(n,384)and chem[1].shape==(n,64)and chem[2].shape==(n,64,25),'Historical field dimensions')
 return dict(batch=batch,orders=orders,prior=stack(clock.gather,n),data=stack(m.temporal.data,n),
    panel=m.temporal.target,refine=np.concatenate(m.ranking.body),chem=chem)
def placement_order(model,orders,d,body,rule):
 out={k:[]for k in orders}
 for j in range(0,len(body),128):
  ix=slice(j,j+128)
  x=placement.apply(model,body[ix],{k:v[ix]for k,v in orders.items()},{k:v[ix]for k,v in d.items()},rule=rule)
  for k,v in x.items():out[k].append(v)
 return {k:np.concatenate(z)for k,z in out.items()}
def place_independent(p):
 orders=p['orders'];panel=p['panel'];data=p['data'];refine=p['refine']
 options={}
 for a,b,moves in [('protected','whole_head',['pair','full','committee']),('explore','head',['strict','evidence'])]:
  pos=placement_order(panel,{a:orders[a]},data,refine,b)
  options[a]=dict(base=orders[a],head=pos[a])
  for key in moves:
   areas=roles.apply(data,pos,panel.known,panel.compatible,rule=key,reference=(orders['protected'],orders['explore']))
   options[a][key]=areas[a]
 return options
def joint_context(p,r,trace):
 n=len(p['batch']['position']);src=p if r is None else r
 rep,group,_=canonical(*src['batch']['entries'][1:])
 # For an earlier library each eligible representative was screened against
 # every current identity by the parent without adding those rows as voters.
 peers=trace['peers'].copy()
 if r is not None:
  peers[peers>=0]+=n;rep=rep+n;group=None
 def side(key):
  x=p['prior'][key]
  return np.concatenate([x,r['prior'][key]])if r is not None else x
 return dict(peers=peers,weights=trace['weights'],origin=np.arange(n),reps=rep,group=group,shared=side('shared'),standard=side('standard'))
def rows(order,model):
 return [[str(s)for s in row]for row in model.service.acc[order]]
def agree(z,known,x):
 require(np.array_equal(np.sort(z,axis=1),np.sort(x,axis=1))and np.array_equal(known[z],known[x]),'Transfer membership or mask changed')
 require(np.array_equal(x[known[z]],z[known[z]]),'Supported ranks changed')
class Ensemble:
 def __init__(self,parent,path,release):
  self.parent=parent;self.release=release
  self.known=parent.service.known
  self.heads=heads.Transfer(path,self.known)
 def library(self,items):
  return prepare(self.parent,items)
 def forecast(self,p,*,reference=None,independent=True):
  """Both modes share only precomputed per-query fields. Context enters Joint alone."""
  app=self.parent;batch=p['batch'];pos=batch['position']
  if not pos:return {},{},{}
  known=self.known;risk=~known
  factors=self.heads.project(*p['chem'])
  shared,site=(p['prior'][k]for k in ('shared','standard'))
  policies=place_independent(p)if independent else {}
  z={}
  if independent:
   for anchor,options in policies.items():
    base=options['base'];direct,articles=transfer.heads(factors,np.arange(len(pos)),base,risk)
    trial=transfer.reassign(base,risk,direct,articles,shared,site)
    options.update(direct=direct,local=trial['local'])
    for k in ['direct','local']:agree(base,known,options[k])
    for opt in (['pair','full','committee']if anchor=='protected'else['strict','evidence']):
     result=options[opt]
     for offer in ('local','direct'):
      placed=result.copy()
      require(np.array_equal(base[risk[base]],result[risk[result]]),'Prior transferred sequence changed')
      placed[risk[result]]=options[offer][risk[base]]
      agree(result,known,placed)
      options[opt+'_'+offer]=placed
    z[anchor]=options
  if reference is False:return z,{},{}
  lib=None if reference is None else reference['batch']
  decision=app.service.analyze(batch,reference=lib)
  trace=decision[2];observed={}
  context=joint_context(p,reference,trace)if trace else None
  for anchor in JOINT:
   outputs=app.service.deliver(decision,strategy=anchor)
   observed[anchor]=outputs
   base=np.array([[app.index[x]for x in outputs[i]['order']]for i in pos],'i4')
   allow=np.asarray([outputs[i]['trust']>0 for i in pos])
   trial=transfer.predict(base,risk,factors,shared,site,context=context)if context is not None else {}
   z[anchor]=dict(base=base)
   for key in ('peers','endorsed'):
    prediction=trial.get(key,base)
    agree(base,known,prediction)
    require(np.array_equal(base[~allow],prediction[~allow]),'Unsupported joint intervention')
    z[anchor][key]=prediction
  return z,observed,trace
 def deliver(self,p,forecasts,anchor,policy):
  values,observed,_=forecasts;batch=p['batch'];ind=anchor in INDEPENDENT
  allowed={'protected':('base','head','pair','full','committee','direct','local'),
     'explore':('base','head','strict','evidence','direct','local'),
     'agreement':('base','endorsed','peers'),'broad_spare':('base','endorsed','peers')}
  for key,tags in (('protected',['pair','full','committee']),('explore',['strict','evidence'])):
   allowed[key]+=tuple(a+'_'+b for a in tags for b in ('direct','local'))
  require(anchor in allowed and policy in allowed[anchor],'Invalid anchor or policy')
  app=self.parent;out=[None]*len(batch['query_id']);indices=app.index
  def format_row(i,evidence,valid):
   item=evidence.get(policy,evidence['base']);base=evidence['base']
   check=batch['query_id'][i]
   row=dict(query_id=check,order=item,eligible=valid,base=base,options=evidence,changes=sum(a!=b for a,b in zip(item,base)))
   if not valid:row['fallback']=batch['fallback'][i].get('reason','upstream screen')
   if not ind:
    prev=observed[anchor][i]if valid else batch['fallback'][i]
    row.update(peers=prev.get('peers',[]),trust=prev.get('trust',0.),parent_independent=prev['independent'])
    require(row['trust']>0 or item==prev['independent'],'Changed with no trusted neighbours')
   require(len(item)==len(set(item))==10,'Top ten failure')
   ranked=[]
   for j,x in enumerate(item):
    h=indices[x];old=int(app.mapping[h])
    ranked.append(dict(rank=j+1,uniprot=x,reviewed_index=h,fixed_axis=old if old>=0 else None,
         direct_historical_support=bool(self.known[h]),anchor_rank=base.index(x)+1 if x in base else None))
   row['ranked']=ranked
   return row
  for i,row in batch['fallback'].items():out[i]=format_row(i,dict(base=row['order']),False)
  if batch['position']:
   opts={k:rows(v,app)for k,v in values[anchor].items()}
   for j,i in enumerate(batch['position']):out[i]=format_row(i,{k:v[j]for k,v in opts.items()},True)
  require(all(x is not None for x in out),'Dropped prediction')
  return out
 def predict(self,items,*,anchor,policy,reference=None):
  ind=anchor in INDEPENDENT
  if ind:require(reference is None,'Independent Prediction cannot use references')
  other=self.library(reference)if reference is not None else None
  p=self.library(items)
  data=self.forecast(p,reference=False if ind else other,independent=ind)
  return self.deliver(p,data,anchor,policy)
