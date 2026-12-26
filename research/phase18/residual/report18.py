"""Cluster sensitivity and closed-pool diagnostics for the temporal update."""
from read18 import *
import matched18 as models
from scipy.stats import t as student
def influence(y,p):
 left=p[y==1];right=p[y==0]
 def compare(u,v):
  a=np.sort(v)
  return (np.searchsorted(a,u,'left')+np.searchsorted(a,u,'right'))/(2.*len(a))
 pos=compare(left,right);neg=1-compare(right,left)
 roc=pos.mean();assert abs(roc-neg.mean())<1e-12
 v=np.empty(len(y))
 v[y==1]=(pos-roc)/len(pos);v[y==0]=(neg-roc)/len(neg)
 assert abs(v.sum())<1e-9
 return roc,v
def groupsci(x,chem,protein):
 def se(g):
  k,ix=np.unique(g,return_inverse=True);n=len(k);z=np.bincount(ix.ravel(),weights=x)
  return (z*z).sum()*n/(n-1),n
 a,c=se(chem);b,p=se(protein);v,_=se(chem.astype('i8')*20429+protein)
 return dict(chem=c,proteins=p,se_component=a**.5,se_receptor=b**.5,se_conservative=max(a,b,a+b-v)**.5)
def discriminate(a,ids,labels,veto,signals):
 q=a.q;t=a.t;y=a.y
 inside=ids[q]==t[:,None];ix=inside.argmax(1)
 compare=inside.any(1)&~veto[q]
 masks={'finalists':compare,'selected':compare&(labels[q]==t[:,None]).any(1),'first':compare&(labels[q,0]==t)}
 rows=[];delta=[];regional=[]
 for k,m in masks.items():
  tags=a.component[q[m]];target=t[m]
  u=y[m];fitted={}
  for name,z in signals.items():
   prob=z['response'][a.locations[q[m]],ix[m]]
   val,infl=influence(u,prob)
   fitted[name]=val,infl,prob
   data=dict(scope=k,method=name,observations=len(prob),queries=len(np.unique(q[m])),positive=u.sum(),
     weak=len(u)-u.sum(),auc=val,brier=np.square(prob-u).mean(),**groupsci(infl,tags,target))
   for descr,w in [('target',target),('paper_target',target+20429*a.paper[q[m]].astype('i8'))]:
    pieces=[]
    for j in np.unique(w):
     loc=w==j;ly=u[loc]
     if ly.min()==ly.max():continue
     pieces.append(auc(ly,prob[loc]))
     regional.append(dict(scope=k,method=name,by=descr,key=j,n=loc.sum(),positive=ly.sum(),auc=pieces[-1]))
    data[descr+'_n']=len(pieces);data[descr+'_mean']=np.mean(pieces)
   rows.append(data)
  for name in ('early','full'):
   z,inf,p=fitted[name]
   for ref,(b,i,pr)in fitted.items():
    if name==ref:continue
    ci=groupsci(inf-i,tags,target);df=min(ci['chem'],ci['proteins'])-1
    h=student.ppf(.975,df)*ci['se_conservative']
    delta.append(dict(scope=k,method=name,reference=ref,delta=z-b,low=z-b-h,high=z-b+h,
       brier=np.mean((p-u)**2-(pr-u)**2),**ci))
 return rows,delta,regional
def report():
 tag='residual_decisions';lock=verified(tag)
 assert lock['plan']==models.PINS
 for key,ref in lock['pins'].items():assert sha(J/(key+'.json'))==ref
 row,state,signals=models.inputs()
 z=read(BASE/'expanded.npz');assert np.array_equal(z.pop('row'),row)
 rows=[];contrasts=[];targets=[];alltests=[];sheets={};details={}
 for panel,a,roles,prior,parent in cs.latest():
  t=a.t;q=a.q;y=a.y*2-1;n=a.n;pos=a.query;j=a.locations;g=a.component
  mask=state['veto'][j];assert np.array_equal(row[j],a.lookup)
  current=z['reference'][j];assert np.array_equal(current,parent)
  assert all(np.array_equal(z[k][j],parent)or np.array_equal(z[k][j][~state['known'][parent]],parent[~state['known'][parent]])for k in z)
  p=cs.metrics(q,t,y,n,a.count,current)
  if panel=='offaxis':
   ix=~state['known'][current]
   assert not state['known'][t].any()
   assert all(np.array_equal(state['known'][u[j]],~ix)for u in z.values())
   info=dict(panel=panel,verified=len(z),active=int(p['active'].sum()),weak=int(p['weak'].sum()),map10=p['map10'][pos].mean(),
      fixed=int(ix.sum()),measured=len(t))
   details[panel]=info
   continue
  measured,paired,local=discriminate(a,state['t'][j],current,mask,signals)
  sheets.update(sign_mechanism=measured,sign_contrast=paired,sign_local=local)
  active=cs.lookup(q,t,y,current)
  baseline=np.where(current[q]==t[:,None],np.arange(1,11),11).min(1)
  ls,sc=np.unique(g[pos],return_inverse=True);sc=sc.ravel()
  cp=sample(g,pos);every=sample(g,np.ones(n,bool))
  collected={};vectors=[]
  for k,o in z.items():
   order=o[j];u=cs.metrics(q,t,y,n,a.count,order)
   assert np.array_equal(order[mask],parent[mask])
   positions=np.where(order[q]==t[:,None],np.arange(1,11),11).min(1)
   d=positions<=10;b=baseline<=10
   features=dict(method=k,changed=np.sum((order!=parent).any(1)),membership=np.sum((np.sort(order,1)!=np.sort(parent,1)).any(1)),
      active_gained=(d&~b&(y>0)).sum(),active_lost=(~d&b&(y>0)).sum(),
      weak_gained=(d&~b&(y<0)).sum(),weak_lost=(~d&b&(y<0)).sum(),leader=(order[:,0]!=parent[:,0]).sum())
   for name,values in u.items():features[name]=values.sum()if name in ('active','weak','weak1')else values[pos].mean()
   features['active1']=u['hit1'].sum()
   assert features['active']-p['active'].sum()==features['active_gained']-features['active_lost']
   features['preference_count']=np.sum(np.any(cs.lookup(q,t,y,order)<0,1)&(u['active']>0))
   features['weak_first_to_active']=((baseline==1)&(y<0)&(u['hit1'][q]>0)).sum()
   features['active_first_to_weak']=((baseline==1)&(y>0)&(u['weak1'][q]>0)).sum()
   rows.append(features)
   collected[k]={ep:u[ep].copy()for ep in ('map10','hit1','active','weak','weak1')}
   vectors.append(np.bincount(sc,weights=(u['map10']-p['map10'])[pos],minlength=len(ls)))
  for name,data in collected.items():
   if name=='reference':continue
   mode,rule=name.split('__')
   refs=['reference']
   if mode=='early':refs+=['exchange1__'+rule,'expected__'+rule]
   if mode=='full':refs+=['exchange__'+rule]if not rule.startswith('first_')else []
   for ref in refs:
    record=dict(method=name,against=ref)
    for key in data:
     d=data[key]-collected[ref][key]
     test,count,loc=(cp,1,pos)if key=='map10'else (cp,pos.sum(),pos)if key=='hit1'else(every,n,slice(None))
     val,lo,hi=range0(d[loc],test,count)
     record.update({key:val,key+'_low':lo,key+'_high':hi})
    contrasts.append(record)
  m=np.stack(vectors,1)
  std=m/np.sqrt(np.square(m).sum(0)).clip(1e-10)
  e=np.abs(std.sum(0));raw=np.zeros(len(e),int);joint=raw.copy()
  rng=np.random.default_rng(184783)
  for _ in range(64):
   signs=2.*rng.integers(0,2,(128,len(ls)),dtype='i1')-1.
   value=np.abs(signs@std)+1e-10
   raw+=(value>=e).sum(0);joint+=(value.max(1)[:,None]>=e).sum(0)
  for i,k in enumerate(z):alltests.append(dict(method=k,trials=len(e)-1,groups=len(ls),delta=m[:,i].sum()/pos.sum(),raw=(raw[i]+1)/8193.,family=(joint[i]+1)/8193.))
 sheets.update(decisions=rows,paired=contrasts,sensitivity=alltests)
 for k,v in sheets.items():table(DST/(k+'.tsv'),v)
 write(DST/'extended.json',dict(parents=sha(J/(tag+'.json')),code=sha(Path(__file__)),review=sha(H/'read18.py'),
     offspring=details,tables={k:sha(DST/(k+'.tsv'))for k in sheets}))
if __name__=='__main__':
 with threadpool_limits(1):report()
