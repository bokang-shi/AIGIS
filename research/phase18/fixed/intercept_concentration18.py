"""Study and identity sensitivity of the posterior nuisance estimate."""
from intercept_sign18 import *
def single_documents(m):
 docs={};owner=np.full(N,-1,'i4')
 with gzip.open(check_meta(DOC),'rt',encoding='utf-8')as stream:
  rows=csv.reader(stream,delimiter='\t')
  fields=next(rows);j=fields.index('q');h=fields.index('doc')
  for parts in rows:
   q=int(parts[j])
   if m['documents'][q]==1:
    g=docs.setdefault(parts[h],len(docs))
    assert owner[q]in(-1,g);owner[q]=g
 np.testing.assert_array_equal(owner>=0,m['documents']==1)
 return owner
def effects(x,y,truth,g):
 keys,a=grouped_auc(x,truth,g);check,b=grouped_auc(y,truth,g)
 np.testing.assert_array_equal(keys,check)
 return keys,a,b
def study0():
 q,ids,slots,scores,proof=accepted()
 info=metadata();owner=single_documents(info)
 assert sha(BANK/'bank_later.npz')==BENCH_HASH['bank_later.npz']
 a=bank();observed=a['signed'][q[:,None],ids]!=0
 v=np.broadcast_to(q[:,None],ids.shape)[observed]
 t=ids[observed];x=scores['nou'][observed];y=scores['conditional'][observed]
 truth=a['signed'][v,t]>0;g=a['groups'][v];doc=owner[v]
 panels=[];units=[]
 for scope,eligible in [('all',np.ones(len(v),bool)),('distant',a['sim'][v]<.5),('near',a['sim'][v]>=.5)]:
  omit={'all':eligible,'single_doc':eligible&(doc>=0)}
  for k in range(4):omit['fold'+str(k)]=eligible&(a['fold'][v]==k)
  for label,axis in [('group',g),('protein',t)]:
   keys,counts=np.unique(axis[eligible],return_counts=True);ix=keys[np.argsort(-counts,kind='stable')]
   for drop in (1,5,10):
    omit['omit_'+label+'_'+str(drop)]=eligible&~np.isin(axis,ix[:drop])
  for label,valid in omit.items():
   r=compare_predictions({'pooled':x[valid],'conditional':y[valid]},[('pooled','conditional')],truth[valid],v[valid],t[valid],a['groups'],scope)
   assert len(r)==1
   r[0].update(case=label,excluded=int(eligible.sum()-valid.sum()))
   panels.append(r[0])
  for tag,label,ix in [('group',g,eligible),('document',doc,eligible&(doc>=0)),('chemical_query',v,eligible),('protein',t,eligible)]:
   groups=label[ix]
   key,proposed,old=effects(x[ix],y[ix],truth[ix],groups)
   if tag in ('document','chemical_query'):
    order=np.argsort(groups,kind='stable')
    hits=np.searchsorted(groups[order],key)
    cluster=g[ix][order[hits]]
   else:cluster=key
   d,lo,hi=ci(proposed-old,cluster)
   units.append(dict(scope=scope,unit=tag,events=int(ix.sum()),mixed=len(key),clusters=np.unique(cluster).size,
       proposal=proposed.mean(),prior=old.mean(),delta=d,low=lo,high=hi,improved=int((proposed>old).sum()),lost=int((proposed<old).sum())))
 out=[table('intercept_sensitivity',panels),table('intercept_units',units)]
 done('intercept_sensitivity',out,initial=sha(REPORT/'intercept_sign.json'),verifier=sha(Path(__file__)),sessions=proof,
    scope='Prespecified descriptive concentration checks after seeing the subgroup contrast. Intervals unadjusted.')
 for r in panels:
  if r['scope']=='distant':log(r['case'],r['measured'],round(r['delta'],6),round(r['low'],6),round(r['high'],6))
if __name__=='__main__':study0()
