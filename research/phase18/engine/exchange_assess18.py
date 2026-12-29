"""Common-panel comparison of adaptive scheduling and candidate substitutions."""
from exchange_frame18 import *
from exchange_plan18 import utility,assemble,solve,responsibility,sigmoid
from metric_light18 import performance
import argparse
SEED=812711
def inputs(d,mode,seed):
 name=f'{mode}_{seed}'
 tag='exchange_fit_'+name
 ref=verified(tag)
 assert ref['config']['evidence']==d.source['sha']
 p=read(O/'exchange'/(name+'.npz'))
 assert np.array_equal(p['origin'],d.origin)and np.array_equal(p['outer'],d.fold)
 return p['role'].astype('f'),p['query'],sha(J/(tag+'.json'))
def templates(mode):
 if mode=='known':return ['confidence','free']
 if mode=='conditional':return ['confidence','free','restore']
 return ['confidence','free','route','blend','restore','sign','reported']
def policies(d,mode,r,p):
 known=d.ids[:,0,:10];new=d.ids[:,1,:10]
 for rule in ('sure','minimal_first','shield','empirical_first'):
  yield rule,d.pred[rule]
 for side,orders in (('known',known),('first',new),('solo',d.pred['solo']),('union',d.pred['original'])):
  yield 'restricted_'+side,orders[:,:10]
 for kind in templates(mode):
  for level in (-2.35,-1.55,-.95,-.45,0.,.6,1.2):
   for penalty in ((0.,.074)if level in (-.95,0.)and kind in ('confidence','blend')else(0.,)):
    key=kind+'_'+str(round(level*100))+('_charge'if penalty else'')
    pos=utility(d.u,d.u_names.tolist(),r,p,mode,kind,penalty,level)
    x=assemble(d.ids,pos)
    yield key,x
    if kind=='confidence'and level in (-1.55,-.45,0.)and not penalty:
     # Preserve order within the first 2 positions of each list. Use newly
     # available extra candidates specifically for measured opportunity.
     for depth in (2,4,7):
      ext=d.ids.copy()
      tail=np.concatenate((ext[:,1,10:12],new[:,depth:]),1)
      ext[:,1,depth:10]=tail[:,:10-depth];yield key+'_expand'+str(depth),assemble(ext,pos)
     pair=d.ids.copy();pair[:,1,:10]=d.pred['original'][:,:10]
     yield key+'_horizon',assemble(pair,pos)
     pair[:,1,:10]=d.pred['solo'][:,:10]
     yield key+'_solo',assemble(pair,pos)
   if kind in ('confidence','blend')and level in (-1.55,-.95,-.45,0.):
    if mode!='known':
     # Ordering-only sensitivity. Keep position decisions unchanged and
     # reorder by predicted response mass. There is no claim of optimality
     # for these substitutions under the original conditional rewards.
     z=r[:,:,:,1]-.14*r[:,:,:,2]
     small=.095/(1+np.arange(16))[None,None]
     rank=np.argsort(-(z+small),axis=2,kind='stable')
     ordered=np.take_along_axis(d.ids,rank,2)
     pos=utility(d.u,d.u_names.tolist(),r,p,mode,kind,0.,level)
     yield kind+'_'+str(round(level*100))+'_freeorder',assemble(ordered,pos)
     ordered[:,0]=d.ids[:,0]
     yield kind+'_'+str(round(level*100))+'_firstorder',assemble(ordered,pos)
def outcome_data(d):
 bundles=[]
 for name in ARMS:
  rows=d.new==(name=='offaxis')
  z,m,pos=panel(name);masks=extra(name,z,m)
  origin=d.origin[rows]
  assert np.array_equal(origin,np.unique(z['q'][m]))
  # Remap to the signed coverage slice, then reuse the unmodified masks.
  q=z['q'];idx=np.full(len(z['query_group']),-1,'i4')
  idx[origin]=np.arange(len(origin))
  z['q']=idx[q];z['query_group']=z['query_group'][origin]
  groups=d.groups[rows]
  bundles.append((name,z,masks,rows,groups))
 return bundles
def measure(d,bundles,mode,r,p,seed=SEED):
 rows=[]
 for key,orders in policies(d,mode,r,p):
  assert orders.shape==(len(d.u),10)
  for arm,z,masks,sel,groups in bundles:
   top=orders[sel]
   for part,keep in masks.items():
    met,ap,valid=performance(z,keep,top)
    v=np.unique(z['q'][keep]);count=d.risk[top[v]].sum(1)
    rows.append(dict(method=mode,rule=key,arm=arm,group=part,seed=seed,**met,first=d.risk[top[v,0]].mean(),
                       new_count=count.mean(),no_held=(count==0).mean(),no_direct=(count==10).mean(),
                       sha256=digest(top.astype('<i2'))))
 return rows
def report(d,bundles,mode,seed=SEED):
 tag=f'exchange_eval_{mode}_{seed}'
 if(J/(tag+'.json')).exists():
  assert verified(tag)['version']==sha(Path(__file__));return
 r,p,h=inputs(d,mode,seed)
 rows=measure(d,bundles,mode,r,p,seed)
 t=F/'exchange'/f'{mode}_{seed}.tsv'
 table(t,rows)
 done(tag,[t],source=h,version=sha(Path(__file__)),plan=sha(Path(__file__).with_name('exchange_plan18.py')))
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--modes',nargs='*',default=None);p.add_argument('--seed',type=int,default=SEED)
 args=p.parse_args();d=common();bundles=outcome_data(d)
 for mode in (args.modes or ('known','joint','blocks','conditional','blind','anchor','shuffle')):
  if (J/f'exchange_fit_{mode}_{args.seed}.json').exists():report(d,bundles,mode,args.seed)
if __name__=='__main__':main()

