"""Compute chemical support for candidates from query-local document offers."""
from register19 import *
from types import SimpleNamespace as NS
REGISTER='a662839d20b323aa405fe3c35f1803d4b59077306190b40d1a9af499dc5ca9fe'
TEACH='d72f38fa144c9b063947e7c5025791240de96f66a4064767b353d882c3215cb9'
DEPLOY='f0a610ae9c02fc29249a7850a7f3b3fd755c5963761e5ee32780f1082db08459'
FEATURE=ASSETS/'evidence'
REPORTS=MEMO/'evidence'
BOOK=BASE/'evidence/witness/teachers'
def historical(g):
 d=g['doc'];t=g['tag'];active=g['sign']
 edge=d.astype('i8')*S+t
 edges,assign,count=np.unique(edge,return_inverse=True,return_counts=True);assign=assign.ravel()
 n=COUNT
 length=np.bincount(d);u=np.bincount(edges//S)
 positive=np.bincount(assign,weights=active)
 specificity=count/length[edges//S]
 ratio=(positive+1.)/(count+2.)
 drug=np.bincount(t,minlength=S);hit=np.bincount(t,weights=active,minlength=S)
 active_rate=(hit+2.)/(drug+4.)
 style=np.bincount(d,weights=g['source'])/length
 assert set(np.unique(style)).issubset({0.,1.})
 endpoint=np.bincount(d,weights=g['endpoint'])/length
 date=np.nan_to_num(g['date'],nan=2005.).clip(1976,2023)
 age=(np.bincount(d,weights=date)/length-2000.)/10.
 graphs={}
 for lab in ['doc','exchange']:
  q=g[lab].astype('i8')*len(g['ix'])+g['identity'][g['local']]
  m=np.bincount(np.unique(q)//len(g['ix']))
  assert m.min()>0
  graphs[lab]=m.astype('f')
 return NS(study=edges//S,owner=edges%S,tests=count,positives=positive,within=specificity,rate=ratio,
    panel=u,volume=length,degree=drug,documents=np.bincount(edges%S,minlength=S),baseline=active_rate,
    source=style,endpoint=endpoint,age=age,groups=graphs)
def select(z,rows):
 # Copy complete subject-local packets, including ragged document-target rows.
 out={k:z[k][rows]for k in ('q','direct')}
 for arm in ('doc','exchange'):
  for name in ('stats','counts','docs'):
   col=arm+'_'+name;out[col]=z[col][rows]
  count=z[arm+'_counts']
  start=np.cumsum(count)-count
  use=np.concatenate([np.arange(start[j],start[j]+count[j])for j in rows])
  for name in ('targets','proximity'):
   col=arm+'_'+name;out[col]=z[col][use]
 return out
def local(a,query,slot):
 val=query['direct'].astype('f')
 hi=val[:,:,[0,2]].max(2);lo=val[:,:,[1,3]].max(2)
 best=np.maximum(hi,lo)
 v=np.arange(len(slot))[:,None];memo={}
 for col,f in enumerate(['binding_positive','binding_weak','inhibition_positive','inhibition_weak']):
  memo[f]=val[v,slot,col]
 memo.update(pos=hi[v,slot],neg=lo[v,slot],any=best[v,slot],diff=hi[v,slot]-lo[v,slot],
  best_pos_gap=hi[v,slot]-hi.max(1,keepdims=True),best_neg_gap=lo[v,slot]-lo.max(1,keepdims=True),
  best_any_gap=best[v,slot]-best.max(1,keepdims=True),prior=a.baseline[slot],
  support=np.log1p(a.degree[slot]),papers=np.log1p(a.documents[slot]))
 return memo
def summarize(a,z,tag,slot):
 # slot defines only requested output addresses. No reduction uses another
 # held row or a supervised candidate roster.
 docs,stats,count,target,proximity=[z[tag+'_'+k]for k in ['docs','stats','counts','targets','proximity']]
 n,k=docs.shape;width=slot.shape[1];length=n*width
 assert k==128 and len(target)==len(proximity)==count.sum()
 row=np.repeat(np.arange(n),count)
 q=np.arange(n)[:,None];edge=target.astype('i8')
 doc=a.study[edge];receptor=a.owner[edge]
 lookup=np.full((n,S+1),-1,'i4');lookup[q,slot]=np.arange(width)
 keep=lookup[row,receptor]>=0
 row,edge,doc,receptor=(v[keep]for v in (row,edge,doc,receptor))
 address=lookup[row,receptor]+row*width
 pair=proximity[keep].astype('f')
 view=np.full((n,COUNT),-1,'i2');view[q,docs]=np.arange(k)
 pos=view[row,doc];assert pos.min()>=0
 peak,second,average,eff,tight,score=stats.astype('f').transpose(2,0,1)
 headline=peak.max(1,keepdims=True)
 # Contributions from each normalized study posterior. This weights studies
 # independently of the number of targets that are finally requested.
 size=a.groups[tag][docs]
 own_peak=peak[row,pos];own_second=second[row,pos];own_score=score[row,pos]
 hi,neg=pair.T
 immediate=np.maximum(hi,neg)
 fraction=a.within[edge];rate=a.rate[edge];prior=a.baseline[receptor]
 conflict=(hi>0)&(neg>0)
 scale=np.log1p(a.panel[doc])
 answered=hi>0
 weight=(a.positives[edge]+.12)/(a.volume[doc]+1.)
 def total(x):
  return np.bincount(address,weights=x,minlength=length).reshape(n,width)
 def best(x,base=0.):
  v=np.full(length,base,dtype='f');np.maximum.at(v,address,x)
  return v.reshape(n,width)
 def add(name,x):
  assert x.shape==(n,width) and np.isfinite(x).all()
  values[name]=x
 def distribute(x):
  v=np.exp(x-x.max(1,keepdims=True))
  return v/v.sum(1,keepdims=True)
 values={}
 add('best',best(own_score,-.5));add('near',best(own_peak))
 add('second',best(own_second));add('mean',best(average[row,pos]))
 add('near_delta',best(own_peak)-headline)
 add('best_delta',best(own_score,-.5)-score.max(1,keepdims=True))
 add('rank',best(1./(pos+1.)))
 add('log_docs',np.log1p(total(np.ones(len(edge)))))
 add('active',best(own_peak*answered))
 add('sure',best(own_score+.045*np.log(weight),-.75))
 add('concentrated',best(own_score+.047*np.log(fraction),-.75))
 add('focused_positive',best(hi-.026*scale,-.25))
 add('focused_negative',best(neg-.026*scale,-.25))
 add('positive_multi',best(np.minimum(hi,own_second)))
 add('distinct',np.log1p(total((a.panel[doc]==1)&answered)))
 add('dual',np.log1p(total(conflict)))
 add('partner_advantage',best(own_peak-immediate))
 add('single_positive',best(hi*(a.panel[doc]==1)))
 add('multiple_positive',best(hi*(a.panel[doc]>1)))
 policies=dict(
   vote=25.*score,
   near=47.*peak-.5*np.log(size),
   repeats=24.*(.60*peak+.40*second)+.85*np.log(eff)-.63*np.log(size),
   coherence=18.*(.46*peak+.20*second+.34*average)+.75*np.log(eff)-.24*np.log(size),
   flat=11.*peak-.16*np.log(size))
 for name,u in policies.items():
  mass=distribute(u)[row,pos]
  eligible=total(mass)
  hit=total(mass*fraction)
  strength=total(mass*fraction*rate)
  add(name+'_offered',eligible)
  add(name+'_tested',hit)
  add(name+'_positive',strength)
  add(name+'_conditional',strength/(hit+.00005))
  add(name+'_max',best(mass*fraction))
  add(name+'_signed',total(mass*fraction*(hi-neg)))
  add(name+'_contrast',total(mass*(rate-prior)))
  if name!='vote':continue
  for desc,t in dict(papers=a.source[doc],date=a.age[doc],endpoint=a.endpoint[doc],
    focus=1./a.panel[doc],likelihood=rate,legs=(a.tests[edge]>1),
    chemistry=immediate,response=hi- neg,offset=own_peak-immediate,
    active_reach=np.exp(20.*(hi-own_peak)),negative_reach=np.exp(20.*(neg-own_peak)),
    multiple=conflict,weak_possible=neg>0,sign=answered,partial=weight,
    share=eff[row,pos]/size[row,pos],panel=scale).items():
   add(desc,total(mass*t)/(eligible+.00005))
  add('diffuse',total(mass*mass)/(eligible+.00005)**2)
 return values
def fields(h,z,slot):
 valid=slot>=0
 assert slot.shape[0]==len(z['q'])
 # Add one neutral padding address that never overwrites an eligible slot.
 # With sparse output requests, unused positions can repeat this sentinel.
 cells=np.where(valid,slot,S)
 # Use only masks on requested outputs. summarize uses the S sentinel below.
 vals={}
 for lab in ['direct','doc','exchange']:
  d=local(h,z,slot.clip(0))if lab=='direct' else summarize(h,z,lab,cells)
  x=np.stack(list(d.values()),axis=2);x[~valid]=0.
  assert np.isfinite(x).all()
  vals[lab]=x.astype('f');vals[lab+'_names']=np.array(list(d))
 return vals
