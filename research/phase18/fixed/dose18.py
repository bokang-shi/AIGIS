"""Counterfactual application of pairwise pharmacology, using the actual stored production routes.

No query response is needed for dose gating or final ranking. Inference uses the shipped
select/exchange and Evidence.independent routines, with archived cross-fitted scores.
"""
from replay import *
from aigis.phase17 import refinement
from admit import inverse
def archive(a):
 path=OUT/'review_scores.npz';stamp=json.loads((OUT/'review_archive.json').read_text('utf8'))
 assert sha(path)==stamp['score']=='14f89b6b107e3ba56bf3a58afeb9a670d633cb86b6c44e073f4b9a8b4a39ce39'
 packet=read(path)
 fixed=('eligible','ids','full_ids','similarity')
 fields={k:packet[k]for k in fixed}
 for part in ('adapted','full','fusion','pairs'):
  fields[part]={k[len(part)+1:]:v for k,v in packet.items()if k.startswith(part+'_')and k not in fixed}
 e=refinement.Evidence.from_scores(**fields)
 assert np.array_equal(e.eligible,a['ok'])
 assert np.array_equal(e.independent(a['orig']),a['rank_review'])
 return e,packet
def place(ids,o):
 idx,seen=inverse(ids,o)
 assert seen.all()
 return idx
def swapfirst(old,proposed,mask):
 """Move an existing winner to the front without changing other relative positions."""
 yes=(old==proposed[:,None])&mask[:,None]
 assert np.all(yes.sum(1)==mask.astype(int))
 return take(old,np.argsort(-yes.astype('i1'),1,kind='stable'))
def competition_out(ids,slots,u):
 return take(ids,competition.exchange(slots,u,protect=4,limit=3,cost=.46))
def effects(a,ids,loc):
 v=np.zeros((N,len(LEFT)),dtype='f')
 left,right=loc[:,LEFT].astype('i4'),loc[:,RIGHT].astype('i4')
 minslot=np.minimum(left,right)
 choose=minslot*(2*ids.shape[1]-1-minslot)//2+abs(right-left)-1
 for k in range(4):
  q=np.flatnonzero(a['fold']==k)
  who=read(G/f'retrained/adapt_views/fold{k}/dose.npz','ids','effects')
  assert np.array_equal(who['ids'],ids[q])
  v[q]=take(who['effects'],choose[q])*np.sign(right[q]-left[q]).astype('f')
 return v
def solve(s,v,loc,weight=1.):
 gaps=np.ascontiguousarray(s[:,LEFT]-s[:,RIGHT]+4.5*v*weight,'f')
 perm=np.empty((len(gaps),10),'i4')
 if solver().solve10(len(gaps),gaps.ctypes.data,perm.ctypes.data):raise ValueError('solver')
 return take(loc,perm)
def compare(z,local,rx,e,graph,a,family):
 ids=z['ids'];u=z['challenge']
 if family=='capture':
  admit=z['entry'];priority=z['priority']+z['boost'];stem='capture_all'
 else:
  admit=local['live_entry'];priority=local['live_priority'];stem='live_supported_46'
 start,loc,s=select(ids,admit.astype('f'),priority.astype('f'))
 assert np.array_equal(rx[stem+'_raw'],start)
 delta=effects(a,ids,loc)
 def exposed(key):return take(z[key],loc)
 def edge(tag):return graph[tag][start[:,LEFT],start[:,RIGHT]]
 pre=solve(s,delta,loc)
 assert np.array_equal(rx[stem+'_pre'],take(ids,pre))and np.array_equal(rx[stem],competition_out(ids,pre,u))
 aligned={}
 for name,values in [('set',e.full_set),('leader',e.leader),('merit',e.admission),('cross',e.cross),('risk',-e.risk)]:
  panel=e.full_ids if name=='set'else e.ids
  at,ok=inverse(panel,start);aligned[name]=(take(values,at),ok)
 def pair_support(raw,ok,minimum=0.):
  margin=raw[:,LEFT]-raw[:,RIGHT]
  return (np.sign(delta)*margin>minimum)&ok[:,LEFT]&ok[:,RIGHT]
 def vote(key,minimum=0.):
  v=exposed(key);return pair_support(v,np.ones_like(v,bool),minimum)
 study=vote('study_signed',.01)
 measured=vote('conditional');strong=vote('active')
 signed=edge('signed');co=edge('co');negative=0.5*(edge('anti')+graph['anti'][start[:,RIGHT],start[:,LEFT]])
 selective=(co>.08)|(negative>.035)|(abs(signed)>.4)
 count=sum(pair_support(raw,ok,.01).astype('i1')for raw,ok in aligned.values())
 head=LEFT[None,:]==0
 rules={
  'stock':None,'no_pair':False,'reduced':.40,'protect1':(~head).astype('f'),
  'supported':np.where(selective,1.,.10),'conditional':measured.astype('f'),
  'dual':(measured&strong).astype('f'),'study':study.astype('f'),
  'conditional_review':(measured&(count>=2)).astype('f'),
  'head_review':np.where(head,count>=3,True).astype('f'),
  'corroborated':np.where((count>=2)&(measured|study),1.,.20),
  'disagreement_only':np.where((signed<-.35)|study,1.,.15),
  'distant':expit(17*(.49-a['sim'][:,None])),
  'close':expit(17*(a['sim'][:,None]-.49)),
 }
 for name,rule in rules.items():
  if rule is None:cand=pre
  elif rule is False:cand=loc
  else:cand=solve(s,delta,loc,np.asarray(rule,'f'))
  yield name,competition_out(ids,cand,u)
def compare_rows(orders,a,p):
 main=[];diff=[];detail=[]
 for family in ('capture','supported'):
  for use_review in (False,True):
   tag=family+('_review'if use_review else '')+'__'
   ref=orders[tag+'stock']
   for key,x in orders.items():
    if not key.startswith(tag):continue
    m=row(a,key,x,scope='later');main.append(m)
    delta=row(a,key,x,ref,scope='later',refname=tag+'stock')
    delta['first_changed']=np.count_nonzero(x[:,0]!=ref[:,0])
    delta['first_true_gain']=np.count_nonzero((labels(a,x)[:,0]>0)&(labels(a,ref)[:,0]<=0))
    delta['first_true_loss']=np.count_nonzero((labels(a,x)[:,0]<=0)&(labels(a,ref)[:,0]>0))
    diff.append(delta)
    main.append(row(p,key,pooled_later(p,x),scope='pooled_later_only'))
    if key.endswith(('__stock','__no_pair','__conditional_review','__corroborated')):
     for sub,where in [('sim35',a['sim']<.35),('multiple',a['n']>1),('single',a['n']==1),('mixed',(a['n']>0)&(a['nw']>0))]:
      detail.append(row(a,key,x,ref,scope=sub,mask=where,refname=tag+'stock'))
   rank=[r for r in main if r['name'].startswith(tag)and r['scope']=='later']
   for r in sorted(rank,key=lambda t:-t['map10'])[:3]:log('leader',r['name'],round(r['map10'],8),int(r['active']),int(r['weak']))
 return table('dose_metrics',main),table('dose_vs_route',diff),table('dose_subsets',detail)
def main():
 a=bank();p=bank(True);z=read(OUT/'scores.npz');local=read(OUT/'live_orders.npz')
 e,packet=archive(a);rx={**read(OUT/'capture_orders.npz'),**local}
 graph=read(OUT/'reference_edges.npz','anti','signed','co')
 orders={}
 for family in ('capture','supported'):
  for name,x in compare(z,local,rx,e,graph,a,family):
   orders[family+'__'+name]=x
   refined=e.independent(x).astype('i2')
   orders[family+'_review__'+name]=refined
  log(family,'interventions sealed',len(orders))
 assert np.array_equal(orders['capture__stock'],a['orig'])
 assert np.array_equal(orders['capture_review__stock'],a['rank_review'])
 file=OUT/'dose_orders.npz';put(file,**orders)
 done('dose_counterfactual',[file,*compare_rows(orders,a,p)],inputs={x:sha(OUT/(x+'.npz'))for x in ('review_scores','scores','live_orders','capture_orders','bank_later','reference_edges')},
   source={x.name:sha(x)for x in [HERE/'dose18.py',HERE/'replay.py',Path(refinement.__file__),Path(competition.__file__)]})
if __name__=='__main__':main()

