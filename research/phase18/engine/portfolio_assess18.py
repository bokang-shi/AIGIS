"""Direct position lock, tail expansion and development profiles."""
from exchange_assess18 import *
import portfolio18 as policy
TIME_FILES=('dae39f0d08961af9762eb5dc3c68c68210cfc57de60fcedffc6e35b7ca821eb3',
            '2a9376d15eec8b3c6981b97c080d1270e2c3c460eab665d3f4383e4369d2c3ad')
BACKGROUND='61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44'
def lineages(arm,origin,direct):
 f=O/'timeline'/f'slate_{arm}.npz'
 assert sha(f)==TIME_FILES[ARMS.index(arm)]
 b=read(f,'origin',*policy.SOURCES,'closed_reverse')
 orig=b.pop('origin')
 assert (np.diff(orig)>0).all()
 ix=np.searchsorted(orig,origin)
 assert np.array_equal(orig[ix],origin)
 return {k:v[ix,:12]for k,v in b.items()}|direct
def coverage():
 p=O/'spatial'/'historical.npz';assert sha(p)==BACKGROUND
 h=read(p,'site_counts','cover_standard_counts')
 return [h[k].sum(0)for k in h]
def portfolio(d):
 profiles=coverage();bundle={}
 for tag in ARMS:
  group=d.new==(tag=='offaxis')
  idx=d.origin[group]
  bridge=lineages(tag,idx,{k:d.pred[k][group]for k in ('early','original','solo')})
  assert all(d.risk[x].all()for x in bridge.values())
  out=policy.predict(bridge,profiles)
  assert np.array_equal(out['early'],bridge['early'][:,:10])
  check=np.array([14,3,4,4,len(idx)-1,1])
  for ix in [check,check[1:2]]:
   trial=policy.predict({k:x[ix]for k,x in bridge.items()},profiles)
   for name,u in out.items():np.testing.assert_array_equal(u[ix],trial[name])
  for name,y in out.items():
   assert (np.diff(np.sort(y,1),axis=1)>0).all()and d.risk[y].all()
   if name not in bundle:bundle[name]=np.full((len(d.u),10),-1,'i2')
   bundle[name][group]=y
 return bundle
def in_positions(d,queue,anchor):
 r=d.pred[anchor].copy()
 mask=d.risk[r]
 idx=np.maximum(np.cumsum(mask,1)-1,0)
 return np.where(mask,np.take_along_axis(queue,idx,1),r)
def profiles(d,o,scope,arms,meta):
 rows=[]
 for arm,z,masks,sel,group in arms:
  top=o[sel]
  for task,keep in masks.items():
   if scope=='brief'and task not in ('all','others'):continue
   rec,a,valid=performance(z,keep,top)
   top1=top[z['q'][keep],0]==z['t'][keep]
   missed=np.sum((z['y'][keep]==0)&top1)
   rows.append(dict(**meta,arm=arm,group=task,**rec,first=d.risk[top[:,0]].mean(),weak1=missed,
       newcount=d.risk[top].sum(1).mean(),digest=digest(top)))
 return rows
def main():
 t=time.time();d=common();arms=outcome_data(d);out=portfolio(d);rows=[]
 tag='portfolio_base_v1'
 f=F/'portfolio/base.tsv'
 if (J/(tag+'.json')).exists():assert verified(tag)['code']==sha(Path(policy.__file__));return
 for mode,v in out.items():
  for anchor in ('restricted','minimal_first','empirical_first','sure','shield'):
   top=v if anchor=='restricted'else in_positions(d,v,anchor)
   rows.extend(profiles(d,top,'all',arms,dict(rule=mode,anchor=anchor)))
 table(f,rows)
 done(tag,[f],code=sha(Path(policy.__file__)),evaluate=sha(Path(__file__)),profile=BACKGROUND,time=TIME_FILES,evidence=d.source,
  duplicates='verified',singleton='verified',seconds=time.time()-t)
if __name__=='__main__':main()
