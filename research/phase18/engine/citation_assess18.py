"""Evaluate the entire risk roster, the 154 nominees and fixed admitted positions.

Historical conditional retrieval asks which *previously unmeasured* protein is
relevant given an event. It is deliberately not labelled full competition.
"""
from paths18 import *
import citation_train18 as tr
import citation_offer18 as c
import linked_assess18 as la
from metric_light18 import population, performance
import gc, argparse
NOVEL='d281527b6402c6db58ae7d2c5d3097d6edae7152049fae50e2d4a37ab3489dc6'
GATES=['sure','minimal_first']
REPLAY=['structured','fused','fused_context','language','citation','attention_rich','attention_structured',
 'structured_shared','language_shared','deranged_shared','structure_combined','placebo_combined','topics_combined',
 'integrated_combined','integrated_active','integrated_reported','integrated_factor','balanced_combined','balanced_pairwise']
def orders(raw,ids):
 # Global accession order breaks ties inside and across forecasters.
 base=np.argsort(ids,axis=1)
 s=np.take_along_axis(raw,base,1)
 h=np.argsort(-s,axis=1,kind='stable')
 return np.take_along_axis(ids,np.take_along_axis(base,h,1),1)
def insertion(anchor,proposed,risk,policy):
 base=anchor.copy();mask=risk[base]
 assert risk[proposed].all()
 if policy=='replace':
  q,j=np.where(mask);base[q,j]=proposed[q,mask.cumsum(1)[q,j]-1]
 else:
  # Insert a consensus first proposal only if a previous system also
  # nominated it among its displayed unfamiliar positions. Never take a
  # position that originally belonged to a supported target.
  assert policy=='confirm'
  q,j=np.where(base==proposed[:,:1])
  for a,b in zip(q,j):
   col=np.flatnonzero(mask[a,:b+1])
   base[a,col]=np.roll(base[a,col],1)
 assert np.array_equal(mask,risk[base])and np.array_equal(base[~mask],anchor[~mask])
 assert np.all(np.diff(np.sort(base,axis=1),axis=1)>0)
 return base
def metadata(k,origin):
 risk=c.foundation((c.LAST if k in c.LATE else k)+'/early','risk')['risk']
 if k in c.LATE:
  bank=la.anchors(k);ix=bank.pop('origin')
  bank={key:bank[key] for key in GATES}
  assert np.array_equal(origin,np.arange(len(origin)))
  assert np.array_equal(origin[ix],ix)
 else:
  ix=np.arange(len(origin));bank={}
 d=la.labels(k,origin[ix]);eligible=risk[d['t']]
 if k in c.LATE:assert (eligible==(k=='offaxis')).all()
 masks={'all':eligible if k not in c.LATE else np.ones(len(eligible),bool)}
 a=read(c.file('registry/full/axis.npz'),'acc')['acc']
 if k=='offaxis':
  z,sets=population(k);ids=sets['identity']
  for field in ('q','t','y'):assert np.array_equal(z[field][ids],d[field])
  assert sha(I/'evaluation/novelty18.npz')==NOVEL
  assert not np.any(sets['hard']&~ids)
  hard=sets['hard'][ids]
  assert np.sum(d['y'][hard])==1726
  masks['hard']=hard
  for name,omit in [('without_Q08211',['Q08211']),('without_two',['Q08211','Q96QP1'])]:
   masks[name]=~np.isin(a[d['t']],omit)
 return ix,bank,d,risk,masks,a
def detail(k,name,ranks,d,keep,axis,receivers):
 q,t,y=[d[v][keep]for v in ('q','t','y')]
 seen=ranks[q]==t[:,None];has=seen.any(1);p=seen.argmax(1)+1;p[~has]=ranks.shape[1]+1
 u=np.unique(t[y==1]);count=np.bincount(t[y==1],minlength=len(axis))
 out=[]
 for width in (1,10,50,154,184):
  if width>ranks.shape[1]:continue
  hit=(p<=width);a=hit&(y==1);w=hit&(y==0)
  num=np.bincount(t[a],minlength=len(axis))
  out.append(dict(panel=k,method=name,depth=width,returned_active=int(a.sum()),returned_weak=int(w.sum()),
    distinct_active=int((num>0).sum()),active_proteins=len(u),average_receptor_recovery=(num[u]/count[u]).mean()))
  if width in (10,154):
   for j in np.unique(t):
    receivers.append(dict(panel=k,method=name,depth=width,receptor=axis[j],active=int(count[j]),weak=int(((y==0)&(t==j)).sum()),
     returned_active=int(num[j]),returned_weak=int((w&(t==j)).sum())))
 return out
def scorer(k,view,v,x,ix,d,risk,sign):
 assert np.array_equal(x['ids'],v['ids'])and np.array_equal(x['origin'],v['origin'])
 assert v['tasks'].tolist()==tr.TASKS
 ids=v['ids'][ix];raw=v['scores'][ix]
 q,t,y=[d[s]for s in ('q','t','y')]
 ii,j=np.where(ids[q]==t[:,None]);assert len(np.unique(ii))==len(ii)
 counts=dict(panel=k,method=view,all_active=int(y.sum()),all_weak=int((y==0).sum()),
   eligible_active=int((y*risk[t]).sum()),eligible_weak=int(((y==0)&risk[t]).sum()),
   offered_active=int(y[ii].sum()),offered_weak=int((y[ii]==0).sum()))
 for label,value in tr.combine(raw).items():
  if len(ii):
   z=value[q[ii],j];lab=y[ii];m,within=la.macro(z,lab,t[ii]);n,query=la.macro(z,lab,q[ii])
   sign.append(dict(counts,head=label,auc=la.auc(z,lab),proteins=m,within_target=within,molecules=n,within_query=query))
  if k=='supported_late'and view+'_'+label not in REPLAY:continue
  yield view+'_'+label,orders(value,ids)
def assess(k,synthetic=None):
 ready='cite_read_'+k
 if (J/(ready+'.json')).exists()and synthetic is None:verified(ready);return
 t=time.time()
 x=tr.available(k,True) if synthetic is None else synthetic
 ix,bank,d,risk,masks,axis=metadata(k,x['origin'])
 main=masks['all'];all_protein=k=='supported_late'
 contrasts=[];stats=[];receivers=[];coarse=[];sign=[];proof={}
 packet={'origin':x['origin'][ix]}
 ref={};archive={}
 def metric(scope,method,sub,top):
  a,p,ok=performance(d,masks[sub],top)
  if k in c.LATE and sub=='all':
   assert ok.sum()==(38046 if all_protein else 1930)
   if all_protein:
    ref_row=ref[(scope,scope,sub)]
    assert np.array_equal(p,ref_row[1])and a==ref_row[0]
  stats.append(dict(panel=k,scope=scope,method=method,subset=sub,**a))
  return a,p,ok
 for gate,base in bank.items():
  for sub,mask in masks.items():
   a,p,ok=performance(d,mask,base)
   stats.append(dict(panel=k,scope=gate,method=gate,subset=sub,**a))
   ref[(gate,gate,sub)]=(a,p,ok)
 def compare(scope,method,base,sub,record):
  a,p,ok=record;b,r,valid=ref[(scope,base,sub)]
  assert np.array_equal(ok,valid)
  if all_protein:assert np.array_equal(p,r);return
  n,lo,hi,om=la.ci(d['block'][ok],(p-r)[ok])
  contrasts.append(dict(panel=k,subset=sub,scope=scope,method=method,reference=base,change=(p-r)[ok].mean(),
      delta_active=a['active_hits']-b['active_hits'],delta_weak=a['weak_hits']-b['weak_hits'],
      blocks=n,lo=lo,hi=hi,omit_min=om))
 def score(name,ids):
  assert (ids>=0).all()and risk[ids].all()and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
  if not all_protein:
   coarse.extend(detail(k,name,ids,d,main,axis,receivers))
   for sub in masks:
    out=metric('unfamiliar_only',name,sub,ids[:,:10])
    ref[('unfamiliar_only',name,sub)]=out
  if name not in REPLAY:return
  packet['risk_'+name]=ids[:,:10].copy()
  for gate,base in bank.items():
   for policy in ('replace','confirm'):
    order=insertion(base,ids[:,:10],risk,policy)
    key=policy+'_'+name
    for sub in masks:
     out=metric(gate,key,sub,order)
     compare(gate,key,gate,sub,out)
     if not all_protein:ref[(gate,key,sub)]=out
    if policy=='replace'and name in ('balanced_combined','integrated_combined','attention_rich'):
     packet[gate+'_'+key]=order
 for key in list(x):
  if key.startswith('top_'):
   team=key[4:];arr=x.pop(key)
   if not all_protein or team in REPLAY:score(team,arr[ix])
   del arr
 stamp('nomination complete',k,round(time.time()-t,2))
 for view in tr.SCHEMES:
  if synthetic is None:
   receipt=verified('cite_learn_'+('before'if k in c.DAYS else'after')+'_'+view,False)
   assert receipt['program']==tr.specs()
   f=tr.prediction(k,view);proof[view]=sha(f);assert receipt['files'][str(f.relative_to(R))]==proof[view]
   v=read(f)
  else:v=dict(ids=x['ids'],origin=x['origin'],scores=np.broadcast_to(np.arange(4,dtype='f'),(*x['ids'].shape,4)),tasks=np.array(tr.TASKS))
  for name,order in scorer(k,view,v,x,ix,d,risk,sign):score(name,order)
  del v;gc.collect();stamp('model',view,k,round(time.time()-t,2))
 checks=[('fused_context','attention_rich'),('fused_context','structured_shared'),('language_shared','deranged_shared'),
    ('language_shared','structured_shared'),('integrated_combined','structure_combined'),('integrated_combined','placebo_combined'),
    ('balanced_combined','integrated_combined'),('integrated_combined','attention_rich'),('integrated_combined','integrated_reported')]
 if not all_protein:
  for m,b in checks:
   for sub in masks:
    compare('unfamiliar_only',m,b,sub,ref['unfamiliar_only',m,sub])
    for gate in bank:compare(gate,'replace_'+m,'replace_'+b,sub,ref[gate,'replace_'+m,sub])
 archive={'retrieval':stats,'contrasts':contrasts,'ceilings':coarse,'receptors':receivers,'measured':sign}
 if synthetic is not None:return archive
 files=[]
 for kind,rows in archive.items():
  if not rows:continue
  f=F/'citations'/k/(kind+'.tsv');table(f,rows);files.append(f)
 f=O/'citations'/(k+'_replay.npz');save(f,**packet);files.append(f)
 done(ready,files,learned=proof,origin=sha(J/('cite_lattice_'+k+'.json')),controls=la.RANK_PINS,strict=NOVEL,seconds=time.time()-t)
if __name__=='__main__':
 assert SCOPE=='publication'
 k=[c.DAYS[-1],*c.LATE][SLOT-1]
 with c.threadpool_limits(TH):assess(k)
