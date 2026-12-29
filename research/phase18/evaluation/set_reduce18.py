"""Combine same-fold forecasts with no outcome access or model updates.

Only label-free signed outputs are read. The compact files retain query and
candidate digests. Raw outputs and fitted models remain with their workers.
"""
from set_data18 import *
import pair_data18 as pp
from pair_rank18 import posterior
from scipy.special import expit,logit
import argparse

def reduce_set(models,valid):
 # Equal vote in predicted probability space. Centering the list logits
 # removes an arbitrary query-level intercept and has no effect on order.
 assert len(models)==4
 n=len(valid)
 prob=np.zeros((n,L,3),'f');rank=np.zeros((n,L),'f');aux=np.zeros((n,5),'f')
 for x,other in models:
  assert x.shape==(n,L,4)and other.shape==(n,5)
  prob+=expit(x[:,:,:3].astype('f'))/4
  aux+=expit(other.astype('f'))/4
  score=x[:,:,3].astype('f')
  rank+=(score-np.where(valid,score,-np.inf).max(1,keepdims=True))/4
 prob=np.concatenate((logit(prob.clip(1.e-7,1.-1.e-7)),rank[:,:,None]),2)
 prob[~valid]=0
 assert np.isfinite(prob).all()and np.isfinite(aux).all()
 return prob.astype('f2'),aux.astype('f2')

def reduce_pair(x):
 c,q,_=posterior(x)
 z=.57*q+.43*c
 assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
 return z.astype('f2')

def source(folder,fold,block,pair):
 slot=1+fold+6*block
 path=folder/f'slot{slot:02d}'
 card=path/'ready.json';r=load(card)
 cfg=r['spec']['config'];spec=r['spec']
 assert cfg['fold']==fold and cfg['slot']==slot and cfg['rep']==0
 if pair:
  assert cfg['linked']==(block==0)and spec['projection']==pp.PROJECTION
  assert tuple(h['head']for h in r['history'])==('reported','conditional','joint','supported','transfer')
 else:
  assert cfg['arm']==block and len(r['history'])==cfg['epochs']
 assert spec['manifest']==CERT and all(sha(HERE/k)==v for k,v in spec['scripts'].items())
 assert tuple(s['name']for s in r['scores'])==(HELD if fold<5 else TEST)
 return path,r,sha(card)

def reduce_panel(items,name,probe=False):
 raw=[]
 common=None
 for j,(path,r,h) in enumerate(items):
  p=path/(name+'_logits.npz');q=path/(name+'.npz')
  assert sha(p)==r['files'][p.name] and sha(q)==r['files'][q.name]
  a=read(p)
  assert str(a['axis_sha256'])==AXIS and str(a['ids_sha'])==stamp(a['ids'])
  assert stamp(a['index'])==next(v['index']for v in r['scores']if v['name']==name)
  if common is None:common={k:v for k,v in a.items()if k not in ('pred','aux','heads')}
  else:
   for k,v in common.items():same(a[k],v)
  if j<4:raw.append((a['pred'],a['aux']))
  else:
   assert list(a['heads'])==['reported','conditional','joint','supported','transfer']
   raw.append(reduce_pair(a['pred']))
 del a
 ids=common.pop('ids')
 if probe:
  m=min(len(ids),100)
  sm0,aux0=reduce_set([(x[:m],y[:m])for x,y in raw[:4]],ids[:m]>=0)
  assert sm0.shape==(m,L,4)
  log('checked',name,m)
  return
 pred,aux=reduce_set(raw[:4],ids>=0)
 return dict(**common,set_logits=pred,set_aux=aux,pair_linked=raw[4],pair_control=raw[5])

def run(slot,probe=False):
 fold=slot-1;assert 0<=fold<=5 and os.environ.get('AIGIS_X18_SCOPE')=='publication'
 assert __debug__
 start=time.time()
 items=[source(SAVE,fold,k,False)for k in range(4)]+[source(pp.PDEST,fold,k,True)for k in range(2)]
 same_training=items[0][1]['checks']
 assert all(a[1]['checks']==same_training for a in items[:4])
 assert items[4][1]['checks']==items[5][1]['checks']
 for a,b in zip(same_training,items[4][1]['checks']):
  assert a['panel']==b['name'] and a['train']==b['total']and a['hash']==b['measured_train_hash']
 spec=dict(slot=slot,fold=fold,manifest=CERT,projection=pp.PROJECTION,
       source=[h for _,_,h in items],code=sha(Path(__file__)))
 folder=SAVE.parent/'setpool'/f'fold{fold}'
 card=folder/'ready.json'
 if not probe and card.exists():
  note=load(card)
  assert note['spec']==spec and all(sha(folder/k)==v for k,v in note['files'].items())
  log('verified',folder);return
 files={}
 for name in (HELD if fold<5 else TEST):
  z=reduce_panel(items,name,probe)
  if probe:continue
  p=folder/(name+'.npz')
  save(p,**z)
  files[p.name]=sha(p)
  log(name,len(z['index']),p.stat().st_size)
  del z;gc.collect()
 if not probe:dump(card,dict(spec=spec,files=files,elapsed=time.time()-start,job=os.getenv('PBS_JOBID','local')))
 log('completed',slot,probe,time.time()-start)
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--slot',type=int,default=int(os.getenv('SLOT','1')))
 parser.add_argument('--probe',action='store_true')
 a=parser.parse_args();run(a.slot,a.probe)

