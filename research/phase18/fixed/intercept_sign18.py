"""Exact same-address comparison against the registered conditional head."""
from intercept_read18 import *
def accepted():
 path=B/'scores.npz';assert sha(path)==OLD['native']
 columns=('conditional','active','observed','weak','priority')
 native=read(path,'ids',*columns)
 meta=metadata();seen=np.zeros(N,bool)
 q0=[];id0=[];score0=[];slots=[];proof={}
 for k in range(4):
  d,proof[str(k)]=check(k,meta);q=d['q'];ids=d['ids']
  assert not seen[q].any();seen[q]=True
  match=ids[:,:,None]==native['ids'][q,None,:]
  assert (match.sum(2)==1).all()
  index=match.argmax(2);slots.append(index)
  r,s,m=d['forecast']
  gate={label:take(native[label][q],index).astype('d')for label in columns}
  gate['difference']=gate['active']-gate['weak']
  gate['nou']=s;gate['recognized']=r;gate['mass']=m;gate['joint']=rule.product(r,s)
  score0.append(gate);q0.append(q);id0.append(ids)
 np.testing.assert_array_equal(seen,meta['safe'])
 q=np.concatenate(q0);ids=np.vstack(id0);idx=np.vstack(slots)
 z={k:np.vstack([w[k]for w in score0])for k in score0[0]}
 np.testing.assert_array_equal(ids,take(native['ids'][q],idx))
 return q,ids,idx,z,proof
def study():
 q,ids,idx,z,proof=accepted()
 for key,pin in BENCH_HASH.items():assert sha(BANK/key)==pin
 a=bank();target=a['signed'][q[:,None],ids];ii=np.broadcast_to(q[:,None],ids.shape)
 control=references()[0][BASE][q]
 inside=(ids[:,:,None]==control[:,None,:]).any(2)
 tests={'sign':(('nou','conditional'),('nou','difference'),('nou','priority')),
        'measured':(('recognized','observed'),),
        'active':(('mass','active'),('joint','active'),('joint','priority'))}
 rows=[]
 for task,pairs in tests.items():
  keep=(target!=0)if task=='sign'else np.ones(target.shape,bool)
  truth=(target!=0)if task=='measured'else target>0
  for tag,sub in [('all',np.ones(target.shape,bool)),('displayed',inside),('distant',a['sim'][q,None]<.5)]:
   if task!='sign'and tag!='all':continue
   support=keep&sub
   scores={k:z[k][support]for k in {v for p in pairs for v in p}}
   labels=truth[support]
   assessed=compare_predictions(scores,pairs,labels,ii[support],ids[support],a['groups'],task)
   for row0 in assessed:row0.update(subset=tag)
   rows.extend(assessed)
 path=table('intercept_sign',rows)
 done('intercept_sign',[path],sources=proof,archive=OLD,role=BASE,benchmark=BENCH_HASH,code=sha(Path(__file__)),
   confirmed=int(ids.size),cohort=digest(q),indices=digest(idx),identities=digest(ids),
   scope='The conditional head of the frozen 72-nominee predictor on common addresses. The current top-ten subset is a secondary analysis.')
 for s in rows:
  if s['subset']=='all'or s['reference']=='conditional':
   log(s['scope'],s['subset'],s['model'],s['reference'],*[round(float(s[v]),6)for v in ('auc','control','delta','low','high','within_query_delta')])
if __name__=='__main__':study()
