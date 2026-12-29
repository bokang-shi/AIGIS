"""Add out-of-fold candidate evidence to the current ordering-only route.

Each head has been calibrated excluding its own outer group. No additional
model is fitted here. Control rankings are reconstructed from an independent
worker before a paired development comparison is allowed.
"""
from rank_replay18 import *
OPS=OUT/'spatial/ordered_decisions.npz'
OLD=OUT/'spatial/portable_decisions.npz'
PREV='a170ce795520a096fbafc2a774681af982dfd00f748fee515b2d5a17129c9bb9'
FIXED='5946058b6ec193a89040b39fa37f39f6ac899704dea95d1584520c9cdfd82b25'
def references():
 card=REMOTE/'position_orders.json'
 receipt=json.loads(card.read_text())
 assert sha(OPS)==receipt['files'][OPS.name]and receipt['rank_hash']==PREV
 fixed=read(OPS)
 assert fingerprint(fixed)==PREV and sha(OLD)==FIXED
 base=read(OLD,'combined__ordering','combined__enter','combined__balanced','combined__screen')
 return fixed,base,sha(card)
def agreement(v,arm,mask,ids):
 ref=predict(v,'base')
 current=condition(arm,v,~mask,ref)
 assert np.array_equal(v['ids'][:,:72],ids)
 return deltas(ids,available(current),available(ref))
def retained(v,chemistry,spatial):
 # Preserve addition order and float32 arithmetic at every stage.
 old=dict(v);old['challenge']=v['challenge']+.12*chemistry
 return old,v['entry']+.31*chemistry,v['priority']+v['boost']+.16*chemistry+.28*spatial
def route2(v,signal,entry,ordering,e,pre):
 x=signal['agreement']
 for tag,admit,order,contrast in [('ordering',0.,.28,0.),('both',.31,.16,.12)]:
  b=dict(v);b['challenge']=v['challenge']+contrast*x
  yield tag,through(b,pre,e,entry+admit*x,ordering+order*x)[1]
def combine(a,z,archive,d,primary,bundle,source):
 choices={};signed={};methods=bundle['methods']
 for k in range(4):
  q=np.flatnonzero(a['fold']==k)
  spatial,first=verify_fold(primary,k,a,z,q)
  alt,second=verify_fold(bundle,k,a,z,q)
  signed[k]=[first,second]
  e,pre,v=evidence_stage(q,k,z,a,archive,d)
  corr=agreement(spatial,'combined',primary['mask'][q],v['ids'])
  state,left,right=retained(v,archive[0][q],corr['agreement'])
  np.testing.assert_array_equal(through(state,pre,e,left,right)[1],source[q])
  for arm in methods:
   diff=agreement(alt,arm,bundle['mask'][q],v['ids'])
   for tag,order in route2(state,diff,left,right,e,pre):
    np.testing.assert_array_equal(order[~bundle['mask'][q]],source[q][~bundle['mask'][q]])
    if arm=='base':
     np.testing.assert_array_equal(order,source[q]);continue
    name=arm+'__'+tag
    if name not in choices:choices[name]=np.empty((N,10),'i2')
    choices[name][q]=order
  del spatial,alt;gc.collect()
  log('assembled ordering-independent residual',bundle['kind'],k,len(choices))
 return choices,signed
def refine(a,choices,fixed,original):
 mem,origin,raw=memory(a);orders={}
 for tag,rule in MEMORY.items():
  controls=exchange(a,mem,origin,raw,original['combined__ordering'],rule)
  np.testing.assert_array_equal(controls,fixed['combined__'+tag])
  for name,value in choices.items():
   out=exchange(a,mem,origin,raw,value,rule)
   np.testing.assert_array_equal(value[:,:5],out[:,:5])
   orders[name+'__'+tag]=out
 return orders
def evaluate(a,orders,fixed,original,bundle):
 p=bank(True);comparison={};rows=[];groups=[];controls=[]
 for key,x in {'adapt_views':a['orig'],'review':a['rank_review'],'previous':original['combined__enter'],
               'best':fixed['combined__enter'],'screen':fixed['combined__screen'],'balanced':fixed['combined__balanced']}.items():
  comparison[key]=metrics(p,pooled_later(p,x))
 assert abs(comparison['best']['map10'][p['n']>0].mean()-.7569371)<1.e-7
 full=np.ones(ALL,bool);tests=bundle['tests'];data={}
 for label,v in orders.items():
  validate(v,a['ok']);arm,gate,mode=label.split('__')
  data[label]=m=metrics(p,pooled_later(p,v))
  refs=['best','adapt_views','review','previous']+([mode]if mode!='enter'else[])
  for ref in refs:rows.append(difference(p,m,comparison[ref],label,ref,full,'pooled'))
  if mode=='enter':
   masks={'later':np.ones(N,bool),'sparse':(a['signed'][:,a['sparse']]>0).any(1),'distant':a['sim']<.5,
      'mixed':(a['n']>0)&(a['nw']>0),**{f'fold{k}':a['fold']==k for k in range(4)}}
   for name,flag in masks.items():
    groups.append(difference(p,m,comparison['best'],label,'best',np.r_[flag,np.zeros(ALL-N,bool)],name))
 for label,v in data.items():
  arm,gate,mode=label.split('__')
  for u,w in tests:
   if u!=arm:continue
   ref='__'.join([w,gate,mode])
   ctrl=data[ref]if w!='base'else comparison['best'if mode=='enter'else mode]
   controls.append(difference(p,v,ctrl,label,ref,full,'pooled'))
 return dict(summary=rows,groups=groups,control=controls,sensitivity=sensitivity(a,orders,fixed['combined__enter']))
def main(kind):
 assert ON_CX3 and kind!='spatial'
 start=time.time()
 a,z,blind,archive,d=setup()
 fixed,original,pin=references()
 primary=registration('spatial',a);bundle=registration(kind,a)
 choices,signed=combine(a,z,archive,d,primary,bundle,original['combined__ordering'])
 orders=refine(a,choices,fixed,original)
 assert len(orders)==6*(len(bundle['methods'])-1)
 out=compressed(bundle['directory']/'spatial_stack.npz',**orders)
 rows=evaluate(a,orders,fixed,original,bundle)
 stem=kind+'_spatial_stack'
 sources=FILES+('spatial_stack18',)
 done(stem,[out,*[table(stem+'_'+k,v)for k,v in rows.items()]],code={k:sha(HERE/(k+'.py'))for k in sources},
    registration=PIN,inputs=[primary['card'],bundle['card']],proof=pin,folds=signed,orders=fingerprint(orders),
    tested=len(orders),seconds=time.time()-start,warning='Exploratory. All calibrated heads excluded their own fold. The same 3,532 earlier orders are retained. Maximum-statistic control applies within this family only.')
 top=max((r for r in rows['summary']if r['reference']=='best'),key=lambda x:x['map10'])
 log('integrated assessor',kind,top)
if __name__=='__main__':main(sys.argv[1])
