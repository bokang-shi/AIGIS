"""Historical-window-equivalent nominations for the registered 2024-25 panel.
Uses the 2016-17 calibrator. Neither the registration arm nor outcomes enter the scoring model.
"""
from all_queries18 import *
import competition18 as base
from threadpoolctl import threadpool_limits
from competition18 import WIDTH,score
AX='44460cf8e1282b623e29f86573d05c27fc0cc82499c9f9f199714d2d6adb1785'
def arrange(k):
 key='horizon_support_'+k
 y=asset(key,k+'.npz','ids','x','origin','cols')
 assert np.array_equal(y['origin'],np.arange(len(y['origin'])))
 file=I/'evaluation'/(k+'_features.npz')
 assert sha(file)==manifest(key)['meta']['vector']
 return y,read(file,'molecule')['molecule']
def table0():
 file=A/'union_place/portable.npz'
 assert sha(file)==AX
 idx=read(file,'arm','origin')
 sel=idx['arm'];i=idx['origin']
 assert sel.sum()==2651 and (~sel).sum()==45100
 assembled={}
 for arm,k in [(True,'offaxis'),(False,'supported_late')]:
  y,v=arrange(k)
  at=sel==arm
  if arm:cols=y['cols']
  else:assert np.array_equal(y['cols'],cols)
  for label,z in [('latent',v),('x',y['x']),('ids',y['ids'])]:
   if label not in assembled:assembled[label]=np.empty((len(i),*z.shape[1:]),z.dtype)
   assembled[label][at]=z[i[at]]
 return dict(assembled,cols=cols,**idx)
@torch.inference_mode()
def screen(g,y):
 day=g.date
 name='rolling_queries_current'
 if (J/(name+'.json')).exists():
  assert verified(name)['code']==sha(Path(__file__))
  return
 h=verified('horizon_counter_'+day)
 nets,models=networks(g);clock,source=prior(g)
 assert h['forecast']==source and h['models']==models and h['axis']==REV
 ref=read(O/'first_study'/day/'reference.npz')
 control={k:torch.as_tensor(ref[k],device=g.dev)for k in nets}
 assert np.array_equal(clock.cpu().numpy(),ref['clock'])

 orig=y['origin'];arm=y['arm'];n=len(orig)
 rows=prep(g,y['x'],y['ids'],y['latent'])
 ids=np.empty((n,16),dtype='i2');rks=np.empty((n,16,len(METHODS)),dtype='u1')
 features=np.empty((n,16,len(FEATURES)),dtype='f2')
 for start in range(0,n,96):
  idx=slice(start,min(n,start+96))
  z,arms=surfaces(g,rows,idx,clock,nets,control)
  top={k:choose(arms[k],16)for k in METHODS}
  pool=slate(top,16)
  ids[idx]=g.target[pool].short().cpu().numpy()
  features[idx]=torch.stack([z[k].gather(1,pool)for k in FEATURES],2).half().cpu().numpy()
  enum=torch.arange(1,17,device=g.dev)[None,None,:]
  rks[idx]=torch.stack([((a[:,None,:]==pool[:,:,None])*enum).sum(2)for a in top.values()],2).byte().cpu().numpy()
  if start==0:
   p=torch.tensor([0,2,5,13,37,2,0],device=g.dev)
   u,v=surfaces(g,rows,p,clock,nets,control)
   assert all(torch.allclose(v[k],arms[k][p],rtol=0,atol=.003)for k in METHODS)
   assert torch.equal(slate({k:choose(v[k],16)for k in METHODS},16),pool[p])
  if start%4800==0:stamp(day,start,n,round(torch.cuda.max_memory_allocated()/2**20))
 assert np.isfinite(features).all()and (np.diff(np.sort(ids,1),axis=1)>0).all()
 assert g.risk[ids].all()and rks.any(2).all()

 sub=read(O/'first_study'/day/'orders.npz','diverse','origin')
 assert np.array_equal(sub['origin'][orig[arm]],orig[arm])
 same=ids[arm]==sub['diverse'][orig[arm],:16]
 stamp('full replay',day,same.sum(),same.size)
 assert same.mean()>.999
 f=O/'rolling'/day/'all.npz'
 save(f,origin=orig,arm=arm,ids=ids,x=features,cols=np.array(FEATURES),ranks=rks,methods=np.array(METHODS),risk=g.risk)
 done(name,[f],axis=REV,scope=SCOPE,n=n,code=sha(Path(__file__)),models=models,
      parent=base.rec('horizon_counter_'+day),counter_code=sha(Path(sys.modules['horizon_counter18'].__file__)),
      source=[pins()['horizon_support_'+m]for m in ('offaxis','supported_late')],order=AX,replay=[int(same.sum()),same.size])
def design(y):
 t=read(O/'rolling/2023_05/all.npz')
 assert np.array_equal(t['origin'],y['origin']) and np.array_equal(t['arm'],y['arm'])
 n=len(t['ids']);w=WIDTH-16
 a,b=y['ids'][:,:w],t['ids']
 assert not t['risk'][a].any()and t['risk'][b].all()
 ids=np.column_stack([a,b])
 assert np.all(np.diff(np.sort(ids,1),axis=1)>0)and ids.min()>=0
 cols=['known','local_order']+['near_'+s for s in y['cols']]+['other_'+s for s in t['cols']]+['arm_'+s for s in t['methods']]
 cols+=['direct_peak','direct_margin','direct_positive','direct_weak','unseen_peak','unseen_margin','direct_volume','other_votes']
 x=np.zeros((n,WIDTH,len(cols)),dtype='f')
 x[:,:w,0]=1;x[:,:w,1]=np.arange(1,w+1);x[:,w:,1]=np.arange(1,17)
 k=2+len(y['cols']);j=k+len(t['cols'])
 x[:,:w,2:k]=y['x'][:,:w];x[:,w:,k:j]=t['x']
 x[:,w:,j:j+len(t['methods'])]=t['ranks']
 d=x[:,:w,2:k];r=x[:,w:,k:j]
 def peak(m,c):return m[:,:,c].max(1,keepdims=True)
 x[:,:,-8]=peak(d,8);x[:,:w,-7]=d[:,:,8]-peak(d,8)
 x[:,:,-6]=peak(d,11);x[:,:,-5]=peak(d,12)
 x[:,:,-4]=peak(r,0);x[:,w:,-3]=r[:,:,0]-peak(r,0)
 x[:,:,-2]=peak(d,13);x[:,w:,-1]=(t['ranks']>0).sum(2)
 assert np.isfinite(x).all()
 return ids,x,[str(k)for k in cols],t

def initial(y):
 tag='rolling_prior_current'
 if (J/(tag+'.json')).exists():verified(tag);return
 fit_info=verified('rolling_parent')
 assert fit_info['year']==2017 and fit_info['code']==sha(Path(base.__file__))
 ids,x,names,meta=design(y)
 assert fit_info['features']==names
 models={h:[base.lgb.Booster(model_file=str(base.path(h,i)))for i in base.SEEDS]for h in base.HEADS}
 v=np.vstack([score(ids[k:k+1250],x[k:k+1250],models)for k in range(0,len(ids),1250)])
 idx=[13,1,0,1,210,len(ids)-1]
 assert np.array_equal(score(ids[idx],x[idx],models),v[idx])
 assert not meta['risk'][v[:,1]].any() and meta['risk'][v[:,2]].all()and np.all(np.diff(np.sort(v,2),axis=2)>0)

 dest=O/'rolling/2023_05/prior.npz'
 base.compressed(dest,arm=meta['arm'],origin=meta['origin'],slate=v,known=~meta['risk'])
 done(tag,[dest],source=sha(Path(__file__)),base=base.rec('rolling_queries_current'),parent=base.rec('rolling_parent'),
   n=len(ids),unfamiliar_top10=int(meta['risk'][v[:,0]].sum()),unfamiliar_top1=int(meta['risk'][v[:,0,0]].sum()))
if __name__=='__main__':
 setup()
 with threadpool_limits(3):
  y=table0();screen(build(FINAL),y)
  gc.collect();torch.cuda.empty_cache();initial(y)
