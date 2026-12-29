"""Seal the inference-only store, test independent service and choose unlabelled examples."""
from roster18 import *
import portable18 as api
import torch
from threadpoolctl import threadpool_limits
sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
def pack():
 assert LOCAL and SCOPE=='publication'and __debug__
 hist=expect('history');fit=expect('fit_absence');follow=expect('follow');expect('predictions')
 data=read(ROOT/'update.npz','packed','targets','reference','known')
 assert hist['views']==list(VIEWS)and follow['policy']==sha(Path(api.shield18.__file__))
 tl=read(A/'forward_union/chronology.npz','origin','arm','first','test')
 early=tl['first']==2024;late=tl['test']
 rows=np.where(late)[0];pieces={}
 for name,h in hist['panels'].items():
  p=R/'evaluation'/(name+'.npz');assert sha(p)==h
  v=read(p,'five','conn','neutral','smiles');where=tl['arm']==(name=='offaxis')
  for k,u in v.items():
   if k not in pieces:pieces[k]=np.empty((len(late),*u.shape[1:]),dtype='U450'if k=='smiles'else u.dtype)
   pieces[k][where]=u[tl['origin'][where]]
 all_packed=pieces['five'][early];aliases=np.unique(np.r_[pieces['conn'][early],pieces['neutral'][early]])
 memory=ROOT/'memory.npz'
 if not memory.exists():compressed(memory,**data,all_packed=all_packed,aliases=aliases)
 else:
  a=read(memory)
  for k,x in dict(data,all_packed=all_packed,aliases=aliases).items():assert np.array_equal(a[k],x)
 files=list(fit['files'])+['memory.npz']
 index=mark('pack')
 doc=dict(stage='through_2024',axis=20429,history=sha(mark('history')),fit=sha(mark('fit_absence')),features=fit['features'],
    modules={m.__name__:sha(Path(m.__file__))for m in [api.kernel18,api.decision18,api.shield18]},
    files={k:sha(ROOT/k)for k in files},views=VIEWS)
 if index.is_file():assert load(index)==doc
 else:write(index,doc)
 stamp('pack',sha(index),len(aliases))
 test=read(ROOT/'queries.npz','packed','slate','row');t=slice(hist['queries'],None)
 assert np.array_equal(test['row'][t],rows)and np.array_equal(test['packed'][t],pieces['five'][late])
 masks=api.collision(test['packed'][t],pieces['conn'][late],pieces['neutral'][late],dict(packed=all_packed,aliases=aliases))
 assert not masks.any()
 base=test['slate'][t]
 wanted=read(ROOT/'shield.npz','challenger','row')
 raw=read(ROOT/'orders.npz','absence__main','row')
 assert np.array_equal(wanted['row'],rows)and np.array_equal(raw['row'],rows)
 app=api.Updated(ROOT,sha(index),'cuda')
 goal=wanted['challenger'];unprotected=raw['absence__main']
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False;torch.set_num_threads(2)
 with torch.inference_mode():
  y,u,_,_,_=app.apply(base,test['packed'][t])
  np.testing.assert_array_equal(y,goal);np.testing.assert_array_equal(u,unprotected)
 del app
 stamp('replayed 2025',y.size,u.size)
 # Test examples depend only on chemistry, earlier offers and prediction changes.
 selected=[];rng=np.random.default_rng(27317)
 for flag in (True,False):
  where=tl['arm'][late]==flag
  for h in [(y!=u).any(1),(y[:,0]!=base[:,0,0]),(np.sort(base[:,0],1)!=np.sort(y,1)).any(1),(y==base[:,0]).all(1)]:
   options=np.setdiff1d(np.flatnonzero(where&h),selected)
   selected+=rng.choice(options,min(3,len(options)),replace=False).tolist()
 s=np.array(selected)
 assert len(s)>=16
 f=ROOT/'fixture.tsv';x=ROOT/'proof.npz'
 probes=[f'trial{j:02d}'for j in range(len(s))]
 table(f,[dict(query_id=name,smiles=pieces['smiles'][rows[j]]) for name,j in zip(probes,s)])
 compressed(x,keys=np.array(probes),packed=pieces['five'][late][s],conn=pieces['conn'][late][s],neutral=pieces['neutral'][late][s],
     base=base[s],correct=y[s],unprotected=u[s])
 app=api.Updated(ROOT,sha(index),'cpu')
 sample=np.r_[s[::-1],s[:4]]
 order,v,guard,_=app.predict(base[sample],pieces['five'][late][sample],pieces['conn'][late][sample],pieces['neutral'][late][sample])
 assert not guard.any()
 np.testing.assert_array_equal(order,y[sample]);np.testing.assert_array_equal(v,u[sample])
 z=np.where(early)[0][:5]
 other,w,guard,_=app.predict(base[:5],pieces['five'][z],pieces['conn'][z],pieces['neutral'][z])
 assert guard[:,0].all()and guard[:,1].all()and np.array_equal(other,base[:5,0])
 seal('portable_replay',[index,f,x],runner=sha(Path(api.__file__)),code=sha(Path(__file__)),forecast=sha(mark('follow')),
    cpu_examples=len(s),retained_earlier=5,repeated=4,off_axis=int(tl['arm'][late][s].sum()),tested=int(len(rows)),checked=int(y.size+u.size))
if __name__=='__main__':
 with threadpool_limits(2):
  if mark('portable_replay').exists():expect('portable_replay')
  else:pack()
