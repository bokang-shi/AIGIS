"""Read only registered historical events for learning, no late response fields."""
import os,sys
from pathlib import Path
import numpy as np,torch
from paths18 import *
from role_features18 import WIDTHS,TOTAL,mask_repeated
from ligand_context18 import history,signed_array,active_bank,PANELS_LATE,PRIVATE
REGISTRATION='433552f7eabd1806c1c13fe3a003bffe7ada54dbca2c9e73d6a4f06e20a88180'
ASSAY_CODE='8b36c62331a9909c8254930e9a2ebf55abd5a715f9037f3ddce455d7472ec195'
PROOFS={'offaxis':'7a60789eb601bd6497ed3d5dfc6e7937ea0b741cf128a570c056ed902ddbf35f',
 'supported_late':'98e34bd3b13c11fe03fdb72e671153fdb757d3696af1802cfe60913f33d939a7',
 'training':'20d640e4c94cd40b3d375bdab497314eeef13a542948bd357756cc96bf5b97d5'}
def audit(label,key):
 p=PRIVATE/'publication/journal'/(label+'.json')
 assert sha(p)==key
 return {name.replace(chr(92),'/'):s for name,s in load(p)['files'].items()}
def targets(h,origins):
 # Ground truth includes known active, known weak and outside-candidate
 # labels. Inconsistent measured pairs were dropped by history().
 a=np.full(len(h['index']),-1,'i4');a[origins]=np.arange(len(origins))
 q=a[h['q']];take=q>=0;q=q[take]
 t=h['t'][take];y=h['y'][take]
 keys=q.astype('i8')*20429+t;order=np.argsort(keys)
 assert np.all(np.diff(keys[order])>0)
 return q,t,y,keys[order],y[order]
def data(name,device,probe=False):
 assert SCOPE=='publication'and name in PROOFS
 tic=time.time();training=name=='training'
 direct=audit('role_pharmacology',ASSAY_CODE);struct=audit('role_structures_'+name,PROOFS[name])
 f=PRIVATE/'publication/results/episodes/role/analogs.npz'
 reg=signed_array(f,REGISTRATION,['origin','fold','bank'])
 bank=reg['bank'];assert np.array_equal(bank[4],active_bank())
 if training:
  q,t,y,keys,grade=targets(history(),reg['origin'])
  seen=bank[reg['fold'][q],t]
  outcome=np.zeros((len(reg['origin']),4),'f')
  outcome[q,2*(~seen).astype('i4')+(y==0).astype('i4')]=1.
 pieces=[];count=0
 for p,s in sorted(struct.items()):
  assert '/structural/'+name+'/'in p
  key=p.replace('/structural/','/direct/')
  a=signed_array(PRIVATE/p,s,['mask','ids','origin','features','fold'])
  b=signed_array(PRIVATE/key,direct[key],['origin','fold','ids','direct'])
  assert np.array_equal(a['origin'],b['origin']) and np.array_equal(a['fold'],b['fold'])
  loc=a['mask'];ix=np.flatnonzero(loc)+count
  assert np.array_equal(a['ids'][loc,:WIDTHS[0]],b['ids'][loc])
  ids=a['ids'][loc];fold=a['fold'][loc]
  assert (ids<20429).all()and (ids[:,0]>=0).all()
  obs=bank[fold[:,None],ids]&(ids>=0)
  assert not obs[:,WIDTHS[0]:-WIDTHS[-1]].any()
  assert np.all(obs[:,:WIDTHS[0]]|(ids[:,:WIDTHS[0]]<0))
  item=dict(ids=ids,seen=obs,origin=a['origin'][loc],direct=b['direct'][loc],raw=a['features'][loc])
  if training:
   assert loc.all()and np.array_equal(item['origin'],reg['origin'][ix])and np.array_equal(fold,reg['fold'][ix])
   qid=ix[:,None].astype('i8')*20429+ids
   indx=np.searchsorted(keys,qid).clip(0,len(keys)-1)
   item['truth']=np.where((keys[indx]==qid)&(ids>=0),grade[indx],-1).astype('i1')
   item['outcome']=outcome[ix];item['fold']=fold
  else:
   assert np.array_equal(ix,item['origin']) and np.all(fold==4)
  count+=len(loc);pieces.append(item)
  if probe:break
 bag={k:torch.as_tensor(np.concatenate([p.pop(k)for p in pieces]),device=device)for k in list(pieces[0])}
 bag['valid']=torch.cat([mask_repeated(u)for u in bag['ids'].split(4096)])
 assert bag['valid'].sum(1).min()>=10
 if training:
  y=bag['truth'];seen=bag['seen'];valid=bag['valid']
  y[~valid]=-1
  stamp('train',len(y),'known A W',int(((y==1)&seen).sum()),int(((y==0)&seen).sum()),
    'masked A W',int(((y==1)&~seen).sum()),int(((y==0)&~seen).sum()),
    'retrievable',int(((y==1).any(1)).sum()),'sec',round(time.time()-tic,1))
  assert not ((y>=0)&~valid).any()
 else:
  if not probe:assert len(bag['ids'])=={'offaxis':2951,'supported_late':45100}[name]
 return bag
def unpack(v,i):
 return [v[k][i]for k in ('raw','ids','direct','seen','valid')]
if __name__=='__main__':
 d=data('training','cpu')

