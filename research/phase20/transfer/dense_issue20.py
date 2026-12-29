"""Package all four experiments without loading any 2025 outcomes."""
from dense_fit20 import *
from issue_field20 import GUARDED,read_prior,integrate
from scipy.special import softmax
def paths(tag):
 return SHELF/f'orders_{tag}.npz'
def finish(tag,m,dense,orders,training):
 index=np.argsort(-dense,axis=1,kind='stable')[:,:256]
 raw=m.targets[index].astype('i2')
 orders[tag]=raw[:,:10]
 for key,weight,keep,cap in [('last',.7,9,1),('move',.7,1,1),('search',1.5,1,2),('focus',3.,1,2)]:
  val=np.take_along_axis(dense,index[:,:48],axis=1)
  orders['integrated__'+tag+'__'+key]=integrate(prior['molecule_entry'],raw[:,:48],val,m.exclude[FIRST:],
                                                known,weight,keep,cap,key=='last')
 for key,board in orders.items():
  assert board.shape==(AFTER,10) and (np.diff(np.sort(board,axis=1),axis=1)>0).all()
  if not key.startswith('integrated__'):assert known[board].all()
 values=io.store(paths(tag),top256=raw,forecast=dense,**orders)
 io.say('sealed orders',tag,values)
 return dict(tag=tag,orders=list(orders),values=values,training=training)
def one(tag):
 dense=np.zeros((AFTER,N),'f')
 training={};orders={}
 for seed in SEEDS:
  model,output,confirmation=path(tag,seed);name=f'{tag}_{seed}'
  report=io.pin(confirmation,archives[name])
  assert report['config']==dict(spec=stamp(),tag=tag,seed=seed)
  assert not report['late_outcomes']and report['training_rows']==20876 and len(report['losses'])==EPOCHS
  io.verified(model,report['model'])
  a=io.npfile(io.verified(output,report['values']),'forecast order direct')
  assert a.forecast.shape==(AFTER,N) and np.isfinite(a.forecast).all()
  assert np.array_equal(a.order[::43],np.argsort(-a.forecast[::43],axis=1,kind='stable')[:,:48])
  dense+=a.forecast/len(SEEDS)
  orders[tag+'__'+str(seed)]=meta.targets[a.order[:,:10]].astype('i2')
  if PLAN[tag][0]:orders[tag+'__direct_'+str(seed)]=meta.targets[a.direct].astype('i2')
  training[name]=dict(arm=tag,seed=seed,model=report['model'],forecast=report['values'],
                      steps=len(report['losses']),loss_start=report['losses'][0],loss_end=report['losses'][-1],
                      seconds=report['time'],probe=report['gap'],device=report['device'],receipt=archives[name])
 return finish(tag,meta,dense,orders,training)
def committee(item):
 tag,parts=item
 acc=np.zeros((AFTER,N),'f')
 for key in parts:
  with np.load(io.verified(paths(key),cards[key]['values']))as z:
   acc+=softmax(z['forecast'],axis=1)/len(parts)
 return finish(tag,meta,np.log(acc.clip(1.e-25)),{}, {})
MIX={'contexts':['full','global','annotation','segments'],'consensus':['positive','positive_graph','chemical','full'],
     'ligand':['positive','chemical'],'locations':['global','segments']}
def main():
 global meta,prior,known,archives,cards
 meta,source=read_meta()
 archives={};references={}
 for i in range(1,len(PACKS)+1):
  record=SHELF/f'pack_{i}.json';p=read(record)
  assert p['spec']==stamp() and not p['late_outcomes']
  archives.update(p['cards']);references[i]=io.sha(record)
 assert len(archives)==len(PLAN)*len(SEEDS)
 prior=read_prior(meta);known=np.zeros(20429,bool);known[meta.targets]=True
 cards={}
 with ProcessPoolExecutor(max_workers=min(12,THREADS),mp_context=mp.get_context('fork'))as pool:
  for card in pool.map(one,PLAN):cards[card['tag']]=card
 with ProcessPoolExecutor(max_workers=min(4,THREADS),mp_context=mp.get_context('fork'))as pool:
  for card in pool.map(committee,MIX.items()):cards[card['tag']]=card
 assert set(cards)==set(PLAN)|set(MIX)
 out=io.note(SHELF/'issuance.json',dict(fits=references,config=stamp(),records=cards,source=io.sha(Path(__file__)),
          original=GUARDED,commitments=MIX,roster=io.sig(meta.row[FIRST:]),outcomes_2025=False))
 io.say('SEALED LANES',len(cards),out)
if __name__=='__main__':
 torch.set_num_threads(1)
 with threadpool_limits(1):main()
