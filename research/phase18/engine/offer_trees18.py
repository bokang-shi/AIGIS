"""Critical alternatives to the neural critic under identical candidate coverage."""
from offer_bank18 import *
from offer_design18 import design
from field_trees18 import options,lgb,SEED
import argparse
MODES=('direct','rank','exposure','sign','rare','potency','hidden','shuffle','rescue')
def features(rows,u,mode):
 return design(*(a.numpy()for a in pack(rows,u)),control=mode)
def trainset(mode,probe):
 rows=data('training','cpu',probe);n=len(rows['ids'])
 rng=np.random.default_rng(SEED)
 cases=[];labels=[];weights=[];groups=[];rlist=[];values=[];totals=np.zeros((3,3),int)
 for i in range(0,min(n,768 if probe else n),384):
  sel=slice(i,i+384)
  t=rows['truth'][sel].numpy();px=rows['amount'][sel].numpy().astype('f')
  ids=rows['ids'][sel].numpy()
  x,r=features(rows,sel,mode)
  j=np.arange(x.shape[1])[None,:]
  must=(t>=0)|(j<5)|((j==64)|(j==65))|((r==1)&(j<rows['direct'][sel].numpy().sum(1,keepdims=True)+2))
  prob=np.where(must,1.,np.where(r==0,.115,.059))
  selected=prob>rng.random(t.shape)
  if mode in ('sign','shuffle'):selected=t>=0
  if mode=='potency':selected=np.isfinite(px)
  if mode=='rank':selected&=(t==1).any(1,keepdims=True)
  w=np.ones(t.shape,'f')if mode=='rank'else (1./prob).astype('f')
  if mode=='rare':w*=np.exp((5.9-x[:,:,0])*.252).clip(.50,4.8)
  if mode=='rescue':
   # Only tilt observed true actives from beyond the direct candidates.
   # Measured weak entries stay explicit negative examples for this head.
   w*=np.where((t==1)&(r==2),3.4,np.where((t==1)&(r==1),1.75,1.))
   w*=np.where(t==0,1.9,1.)
  per=selected.sum(1)
  groups.extend(per[per>0].tolist())
  cases.append(x[selected].astype('f2'));labels.append(t[selected]);weights.append(w[selected])
  rlist.append(ids[selected]);values.append(px[selected])
  totals+=np.bincount((r[selected]*3+t[selected]+1).ravel(),minlength=9).reshape(3,3)
  if i%38400==0: stamp(mode,'design',i,tuple(cases[-1].shape))
 del rows;gc.collect()
 x=np.concatenate(cases);del cases
 t=np.concatenate(labels);w=np.concatenate(weights)
 assert len(x)==sum(groups)and w.min()>0 and np.isfinite(x).all()
 if mode=='potency':y=np.concatenate(values).astype('f')
 elif mode=='rank':y=(t+1).astype('i4')
 elif mode=='exposure':y=(t>=0).astype('i4')
 else:y=(t==1).astype('i4')
 report=dict(rows=len(t),queries=n,groups=len(groups),columns=x.shape[1],population=totals.tolist(),permutes=0)
 if mode=='shuffle':
  key=np.concatenate(rlist);ix=np.argsort(key,kind='stable');z=y.copy()
  for p in np.split(ix,np.flatnonzero(np.diff(key[ix]))+1):z[p]=y[rng.permutation(p)]
  assert np.array_equal(np.bincount(key,weights=y),np.bincount(key,weights=z))
  report['permutes']=int((z!=y).sum());assert report['permutes']>0
  y=z
 stamp(mode,report)
 return lgb.Dataset(x.astype('f'),label=y,weight=w,group=groups if mode=='rank'else None,free_raw_data=True),report
def replay(model,mode,arm,stop,probe):
 rows=data(arm,'cpu');scores=[];n=len(rows['ids'])
 for i in range(0,min(n,384 if probe else n),384):
  sl=slice(i,i+384)
  x,r=features(rows,sl,mode);v=x.astype('f2').astype('f')
  if i==0:
   ix=np.array([1,0,3,1,len(x)-1])
   u,s=features(rows,ix,mode)
   assert np.array_equal(u,x[ix])and np.array_equal(s,r[ix])
  def predict(a,t):
   return model.predict(a.reshape(-1,a.shape[2]),raw_score=True,num_iteration=t,num_threads=TH).reshape(a.shape[:2])
  out=[]
  for t in sorted(set((min(80,stop),stop))):
   z=predict(v,t)
   if i==0:np.testing.assert_allclose(z[ix],predict(v[ix],t),atol=1.e-8)
   out.append(z.astype('f2'))
  scores.append(np.stack(out,2))
 head=np.concatenate(scores);assert np.isfinite(head).all()
 stamp(mode,arm,head.shape)
 return dict(head=head,ids=rows['ids'][:len(head)].numpy(),origin=rows['origin'][:len(head)].numpy())
def run(mode,probe):
 tag='offer_tree_'+mode
 folder=M/'offer_trees';f=folder/(mode+'.txt');spec=folder/(mode+'.json')
 pars,rounds=options(mode,probe)
 if probe:pars['min_data_in_leaf']=12
 meta=dict(mode=mode,script=sha(Path(__file__)),bank=GUARD,split=PARTITION,assays=ASSAY,lgb=lgb.__version__,
    settings=pars,rounds=rounds,sources={q:sha(Path(__file__).with_name(q))for q in ('offer_bank18.py','field_trees18.py','offer_design18.py','field_sources18.json','offer_sources18.json')})
 if not probe and (J/(tag+'.json')).exists():assert verified(tag)['meta']==meta;return
 if not probe and spec.exists():
  q=load(spec);assert q['meta']==meta and q['weights']==sha(f)
  model=lgb.Booster(model_file=str(f))
 else:
  training,info=trainset(mode,probe)
  start=time.time()
  def show(t):
   if (t.iteration+1)%40==0:stamp(mode,'fit',t.iteration+1,round(time.time()-start,2))
  model=lgb.train(pars,training,num_boost_round=rounds,callbacks=[show])
  del training;gc.collect()
  if not probe:
   p=tmp(f);model.save_model(str(p));p.replace(f)
   write(spec,dict(meta=meta,weights=sha(f),design=info,gain=model.feature_importance('gain').tolist()))
   model=lgb.Booster(model_file=str(f))
 files=[f,spec]
 for arm in ('offaxis','supported_late'):
  z=replay(model,mode,arm,rounds,probe)
  if not probe:
   p=O/'offer_trees'/mode/(arm+'.npz')
   h=tmp(p)
   with h.open('wb')as sink:np.savez_compressed(sink,**z)
   h.replace(p);files.append(p)
 if not probe:done(tag,files,meta=meta)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--modes',nargs='+',choices=MODES)
 p.add_argument('--probe',action='store_true')
 a=p.parse_args();torch.set_num_threads(1)
 for mode in a.modes or [MODES[SLOT-1]]:run(mode,a.probe);gc.collect()
if __name__=='__main__':main()

