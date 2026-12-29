"""Development-only grouped fits for paired programme discrimination."""
from score import *
import prefix_data18 as nested
import model
VIEWS=model.VIEWS
POLARITY='measured-active-given-reported-v1'
def dest(k):return DEST/f'held_{k}.npz'
def params(k):return DEST/f'model_{k}.json'
def proof(k):return LOG/f'fold_{k}.json'
def stamps():
 return {p:sha(ZONE/(p+'.py'))for p in ('sources','score','addresses','anchors','readout','model','train')}
def fold_inputs(x,ok,k,small):
 query,t,raw,tracker=nested.recovery(k,x)
 eligible=ok[query]
 assert (x['fold'][query]>=0).all()and (x['fold'][query]<=3).all()
 if small:
  rng=np.random.default_rng(6728);eligible&=rng.random(len(query))<.08
 q=query[eligible].astype('i4');ids=t[eligible,:WIDTH].astype('i2')
 raw=raw[eligible,:WIDTH]
 assert np.array_equal(ids,x['eligible'][x[f'slate{k}'][q,:WIDTH]])
 te=x['fold'][q]==k
 assert not np.intersect1d(x['groups'][q[te]],x['groups'][q[~te]]).size
 for meta in tracker:
  g=meta['receiver'];assert meta['group']==route(k,g)
 return q,ids,raw,te,tracker
def compile_block(g,x,ok,k,small=False):
 q,ids,raw,test,tracker=fold_inputs(x,ok,k,small)
 log('source',k,len(q),host())
 blocks,names=model.table_matrix(g,q,ids)
 blocks['native'],names['native']=model.baseline(raw)
 log('paired profiles',k,len(q),host())
 # Training reader returns zeros for all held outcomes. Narrower
 # fingerprint abstentions are also removed from calibration addresses.
 tmp=training(k,x)
 y=tmp[q[:,None],ids]
 assert not y[test].any()
 del tmp;gc.collect()
 group=x['groups'][q];tr=~test
 _,ii,count=np.unique(group[tr],return_inverse=True,return_counts=True)
 weight=np.zeros(len(q),'d');weight[tr]=count[ii.ravel()]**(-.33)
 weight[tr]/=weight[tr].mean()
 i,j=np.nonzero((y!=0)&tr[:,None])
 assert test[i].sum()==0
 held=(np.repeat(np.flatnonzero(test),WIDTH),np.tile(np.arange(WIDTH),test.sum()))
 assert not np.intersect1d(group[i],group[held[0]]).size
 rng=np.random.default_rng(250975+k)
 offer=(rng.random(y.shape)<.2)|(y!=0)
 a,b=np.nonzero(offer&tr[:,None])
 X,features=model.terms(blocks,names,'support',(a,b))
 survey=weight[a]*np.where(y[a,b]==0,5.,1.)
 response=model.fit(X,features,(y[a,b]!=0).astype('d'),survey,28.)
 del X;gc.collect()
 log('registration',k,response['training'],response['positives'],host())
 report=model.apply(blocks,names,'support',held,response)
 package={'registration':response};values=[];loss={}
 presence=blocks['support'][held[0],held[1],0].reshape(test.sum(),WIDTH)
 for mode in VIEWS:
  X,features=model.terms(blocks,names,mode,(i,j))
  beta=model.fit(X,features,(y[i,j]>0).astype('d'),weight[i],18.)
  del X
  p=model.apply(blocks,names,mode,held,beta)
  package[mode]=beta;values.append(p)
  loss[mode]=[beta['initial'],beta['loss']]
  log('sign',k,mode,len(features),round(beta['loss'],4),host())
 it=np.asarray([0,3,1,2,16,5,2,1,3],dtype='i4')
 loc=np.flatnonzero(test)[it]
 c,z=model.addressed(g,q[loc],ids[loc])
 small_report,small_sign=model.score_block(raw[loc],ids[loc],c,z,package)
 np.testing.assert_allclose(small_report,report.reshape(test.sum(),WIDTH)[it],rtol=1.e-9,atol=1.e-8)
 for j0,v in enumerate(VIEWS):np.testing.assert_allclose(small_sign[v],values[j0].reshape(test.sum(),WIDTH)[it],rtol=1.e-9,atol=1.e-8)
 orders=np.stack(values).reshape(len(values),test.sum(),WIDTH)
 raw_meta=dict(q=q[test],ids=ids[test],support=presence.astype('i2'),
   reported=report.reshape(test.sum(),WIDTH).astype('f'),conditional=orders.astype('f'),modes=np.array(VIEWS))
 setup=dict(profiles=sha(CARD),code=stamps(),cohort=digest(q),labels=digest(y[tr]),training=digest(q[tr]),
     held=digest(q[test]),train_groups=digest(np.unique(group[tr])),test_groups=digest(np.unique(group[test])),
     references=tracker,sign_rows=len(i),positive_sign=int((y[i,j]>0).sum()),registration_rows=len(a),
     held_labels=0,identity_abstentions=(~ok).sum(),scope=POLARITY,source=BENCH_HASH['bank_later.npz'],
     objective=loss,replayed=int(small_report.size*(1+len(VIEWS))))
 return package,raw_meta,setup
def verify_fit(k):
 note=json.loads(proof(k).read_text())
 assert note['profiles']==sha(CARD)and note['code']==stamps() and note['held_labels']==0
 assert note['files'][params(k).name]==sha(params(k))and note['files'][dest(k).name]==sha(dest(k))
 assert note['source']==sha(ZONE/'sources.py')
 r=read(dest(k))
 assert tuple(r['modes'])==VIEWS
 return r,note
def run(small):
 assert not ON_CX3
 x,p,ids,ok=slate()
 spec=model.Gallery(load_scores())
 for k in range(4):
  if proof(k).exists()and not small:
   verify_fit(k);continue
  start=time.monotonic();model0,raw,info=compile_block(spec,x,ok,k,small)
  if small:log('smoke proof',k,info['replayed']);return
  assert not(dest(k).exists()or params(k).exists())
  jwrite(params(k),model0);compressed(dest(k),**raw)
  # source is reserved for the immutable source-code digest.
  info['benchmark']=info.pop('source')
  scorecards('fold_'+str(k),[dest(k),params(k)],fold=k,elapsed=time.monotonic()-start,**info)
  verify_fit(k)
  log('sealed',k,len(raw['q']),host(),round(time.monotonic()-start,2),nbytes())
  del raw,model0;gc.collect()
if __name__=='__main__':run('--smoke'in sys.argv)
