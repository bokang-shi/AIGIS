"""Open the date-isolated 2025 eligible pairs only after forecasts are pinned."""
from issue import *
from scipy.stats import rankdata
SEALED='adfc8f6c05295e76100d8f14d422f5eadeba7bb70957f3271e1d23947a7a32b2'
VARIANTS=('primary','component_disjoint','transitive_all_keys')
DEFAULT=VARIANTS[-1]
ANCHORS=('semantic_early_strict','semantic_sure_full','semantic_sure_pair')
def signed():
 origin=c.item(c.pinned(OUT/'issued.json',SEALED));c.insist(origin['contract']==lock())
 x=tables();index,scope=selected(x)
 raw=c.read(c.pinned(OUT/'issued.npz',origin['data']),'index',*scope,*origin['forecast'])
 c.same(index,raw.pop('index'))
 for k,j in scope.items():c.same(j,raw.pop(k))
 full=flatten(x,index)
 for k,record in origin['forecast'].items():c.insist(c.digest(route.core.take(full,raw[k]).astype('i2'))==record)
 est=c.read(c.pinned(OUT/'estimates.npz',origin['expected']),'index',*origin['field_candidates'],*origin['fields_queries'])
 c.same(est.pop('index'),index)
 earlier0=earlier()
 sf=release();s=c.read(c.pinned(REAL/'rarity/prefix.npz',sf['semantic']),'arm','origin','queue','local_deadline')
 for k in ('origin','arm'):c.same(s[k],x.tl[k])
 c.same(s['queue'],x.x['queue'])
 comp=c.read(older('portable.npz'),*ANCHORS,'semantic_log2_-0.5')
 return NS(names=tuple(raw),ids=index,scope=scope,matrix=full,raw=raw,estimated=est,history=x,
       earlier=earlier0,deadline=s['local_deadline'][index],reference=comp)
def population(b,name):
 which=name==PANELS[0]
 j=np.flatnonzero(b.scope['arm']==which);global_rows=b.ids[j];ids=b.scope['origin'][j];n=len(ids)
 c.insist((b.history.tl['first'][global_rows]==2025).all()and not b.history.tl['train'][global_rows].any())
 p=source(name)
 m=c.read(p,'q','t','first','last','report_pair','report_doc','report_year','report_endpoint','doc_id','year','q_year_max')
 if not which:m.update(c.read(p,'report_ep'))
 lookup=np.full(len(m['year']),-1,'i4');lookup[ids]=np.arange(n)
 row=lookup[m['q']];pair=m['report_pair']
 f='conservative_'+name
 g=c.read(c.pinned(E/'publication_guard18.npz',GUARD),f+'_query_keep',f+'_pair_keep',f+'_report_keep')
 query,ok,allowed=(g[f+'_'+k+'_keep']for k in ('query','pair','report'))
 if which:
  z=c.read(c.pinned(E/'offaxis_identity.npz',IDENTITY),'identity_query_keep','identity_pair_keep','identity_report_keep')
  for v,k in zip((query,ok,allowed),('query','pair','report')):v&=z['identity_'+k+'_keep']
 c.insist(query[ids].all())
 selected0=(row>=0)&ok
 pairs=np.flatnonzero(selected0)
 c.same(np.unique(row[pairs]),np.arange(n))
 reports=allowed&selected0[pair]
 for v in (m['first'][pairs],m['last'][pairs],m['year'][ids],m['q_year_max'][ids],m['report_year'][selected0[pair]]):
  c.insist((v==2025).all(),'unexpected label year')
 c.insist(not np.intersect1d(pairs,b.earlier[PANELS.index(name)].pairs).size)
 q=row[pairs];t=m['t'][pairs].astype('i4')
 c.insist((b.history.known[t]==(not which)).all()and len(np.unique(q.astype('i8')*20429+t))==len(t))
 # Only approved, unambiguous 2025 pairs can enter the score.
 with np.load(p,allow_pickle=False)as f:y=f['y'][pairs].astype('i1')
 c.insist(np.isin(y,[0,1]).all())
 k=np.full(len(row),-1,'i4');k[pairs]=np.arange(len(pairs))
 events=k[pair[reports]]
 source_doc=m['doc_id'][m['report_doc'][reports]]
 c.insist(not np.intersect1d(source_doc,np.r_[b.history.tl['offaxis_paper'],b.history.tl['supported_late_paper']]).size)
 endpoint=m['report_endpoint'if which else'report_ep'][reports]
 _,doc=np.unique(source_doc,return_inverse=True);_,ep=np.unique(endpoint,return_inverse=True)
 cells=np.unique(np.column_stack((events,doc.ravel(),ep.ravel())),axis=0)
 c.same(np.unique(cells[:,0]),np.arange(len(t)))
 block=groups(n,[(q[events],source_doc)])
 targets=np.unique(b.earlier[PANELS.index(name)].t)
 tally=np.bincount(q[y==1],minlength=n)
 old=np.isin(t,targets)
 positive=tally>0
 membership={k:b.scope[k][j]for k in VARIANTS}
 return NS(name=name,n=n,locations=j,ids=ids,lookup=global_rows,q=q,t=t,y=y,count=tally,query=positive,
       paper=block,component=b.history.tl['component'][global_rows],event=cells,
       key=c.digest(np.column_stack((q,t,y))),old=old,mask=membership)
def orders(b,a,k,semantic=True):
 if k in ANCHORS:return b.reference[k][a.lookup]
 ix=a.locations;z=b.raw[k][ix]
 out=route.core.take(b.matrix[ix],z)
 mask=z>=30
 if semantic and mask.any():
  count=mask.sum(1);prefix=np.arange(10)[None,:]<count[:,None]
  y=out.copy();y[mask]=b.deadline[ix,count][prefix]
  c.same(np.sort(out),np.sort(y));out=y
 if k==REF:c.same(out,b.reference['semantic_log2_-0.5'][a.lookup])
 c.valid(out)
 return out
def arrays(a,out):
 hit=out[a.q]==a.t[:,None];admitted=hit.any(1)
 active=admitted&(a.y==1);weak=admitted&(a.y==0)
 i,j=np.nonzero(hit&(a.y==1)[:,None])
 flags=np.zeros(out.shape,'i1');flags[a.q[i],j]=1
 recall=flags.sum(1)/a.count.clip(min=1)
 credit=flags*flags.cumsum(1)/np.arange(1.,11.)
 ap=credit.sum(1)/a.count.clip(min=1)
 return NS(active=active,weak=weak,ap=ap,hit1=flags[:,0],hit=flags.any(1),recall=recall,items=out)
def axis(a,mask):
 include=mask[a.q];pos=mask&a.query;active=include&(a.y==1);weak=include&(a.y==0)
 total=np.bincount(a.t[active],minlength=20429);positive=total>0
 return NS(rows=mask,pos=pos,hit=active,weak=weak,valid=positive,total=total,
   values=dict(rows=int(mask.sum()),positive=int(pos.sum()),active=int(active.sum()),weak=int(weak.sum()),
      proteins=int(positive.sum()),groups=int(len(np.unique(a.paper[pos]))),components=int(len(np.unique(a.component[pos]))),
      previous=int((active&a.old).sum()),new=int((active&~a.old).sum()),new_targets=int(len(np.unique(a.t[active&~a.old])))))
def metric(a,z,h):
 use=h.pos;hit=z.active&h.hit;errors=z.weak&h.weak
 count=np.bincount(a.t[hit],minlength=20429)
 return dict(map10=float(z.ap[use].mean()),actives=int(hit.sum()),weak=int(errors.sum()),
    weak_rate=float(errors.sum()/max(1,h.weak.sum())),hit1=float(z.hit1[use].mean()),hit10=float(z.hit[use].mean()),
    recall=float(z.recall[use].mean()),macro=float((count[h.valid]/h.total[h.valid]).mean()),
    receptors=int((count>0).sum()),new_recovery=int((hit&~a.old).sum()),new_proteins=int(len(np.unique(a.t[hit&~a.old]))))
def compare(a,z,y,h,known):
 mask=h.rows
 rise=int((z.active&~y.active&h.hit).sum());fall=int((y.active&~z.active&h.hit).sum())
 u=z.items[mask];v=y.items[mask]
 return dict(active_added=rise,active_lost=fall,weak_added=int((h.weak&z.weak&~y.weak).sum()),
    weak_lost=int((h.weak&y.weak&~z.weak).sum()),changed=int((u!=v).any(1).sum()),
    membership=int((np.sort(u)!=np.sort(v)).any(1).sum()),admission=int((known[u]!=known[v]).any(1).sum()),
    direct=sum(map(int,known[u].sum(0))),improved=int(((z.ap-y.ap)[h.pos]>1.e-9).sum()),lowered=int(((z.ap-y.ap)[h.pos]<-1.e-9).sum()))
def boot(group,pos,seed=14245):
 labs,s=np.unique(group[pos],return_inverse=True);n=len(labs)
 return NS(id=s.ravel(),size=n,matrix=np.random.default_rng(seed).multinomial(n,np.ones(n)/n,size=3000).astype('f'))
def delta(dx,pair):
 v=np.bincount(pair.id,weights=dx,minlength=pair.size);n=np.bincount(pair.id,minlength=pair.size)
 draws=(pair.matrix@v)/(pair.matrix@n).clip(min=1)
 if pair.size<2:return dict(point=float(dx.mean()))
 leave=(v.sum()-v)/(n.sum()-n).clip(min=1)
 return dict(point=float(v.sum()/n.sum()),n=int(len(dx)),groups=pair.size,low=float(np.quantile(draws,.025)),
      high=float(np.quantile(draws,.975)),omit_largest=float(leave[n.argmax()]),min_leave=float(leave.min()),max_leave=float(leave.max()),
      equal_group=float((v/n).mean()))
def receipts(a):
 return dict(source=a.key,identity=c.digest(a.ids),components=c.digest(a.component),groups=c.digest(a.paper))
def score():
 b=signed();output={}
 controls=(REF,FIXED,PRIMARY,*ANCHORS,'adapt_without_-0.5','adapt_control_-0.5','direct_raw','direct_calibrated')
 for name in PANELS:
  a=population(b,name)
  subsets={k:axis(a,m)for k,m in a.mask.items()}
  reference=arrays(a,orders(b,a,REF));records={}
  for k in (*b.names,*ANCHORS):
   output0=arrays(a,orders(b,a,k))
   scores={tag:metric(a,output0,h)for tag,h in subsets.items()}
   h=subsets[DEFAULT]
   records[k]=dict(metrics=scores,effect=compare(a,output0,reference,h,b.history.known),
     order_sha=c.digest(output0.items.astype('i2')))
  if name=='offaxis':
   for k in ('raw','calibrated','response','null_share','wide'):
    v=records['fixed_'+k]['metrics'][DEFAULT];c.insist(v==records[REF]['metrics'][DEFAULT])
  h=subsets[DEFAULT];blocks=boot(a.component,h.pos);papers=boot(a.paper,h.pos)
  paired={}
  for endpoint in (FIXED,PRIMARY,'adapt_without_-0.5','direct_calibrated'):
   r=arrays(a,orders(b,a,endpoint));out={}
   for control in controls:
    if control==endpoint:continue
    y=arrays(a,orders(b,a,control));gap=(r.ap-y.ap)[h.pos]
    out[control]=dict(components=delta(gap,blocks),papers=delta(gap,papers))
   paired[endpoint]=out
  output[name]=dict(receipts=receipts(a),rosters={k:j.values for k,j in subsets.items()},results=records,paired=paired)
  c.stamp('eligible',name,h.values)
 p=OUT/'development.json';c.write(p,dict(lock=SEALED,code=c.sha(Path(__file__)),panels=output))
 c.stamp('complete',c.sha(p))
 for k in (*ANCHORS,*b.names):
  rows=[output[name]['results'][k]['metrics'][DEFAULT]for name in PANELS]
  print(k, *(f"{s['map10']:.6f} {s['actives']} {s['weak']} {s['receptors']}"for s in reversed(rows)))
if __name__=='__main__':score()

