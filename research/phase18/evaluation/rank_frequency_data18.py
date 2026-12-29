"""Pinned historical background. This filename is never accepted for a panel."""
from rank_spatial_input18 import *
BACKGROUND='2b037baa0e2be74948d418c7ba4807ac4f5cbf76db04521d3a04b598791ae366'

def history(x):
 f=PUB/'results/spatial/historical.npz';card=PUB/'journal/structure_nomination_history.json'
 assert sha(card)==BACKGROUND
 cert=journal('structure_nomination_history',f)
 assert cert['sources'][2]==GATE_SHA and cert['code']==sha(H.parent/'engine/spatial_prior18.py')
 assert cert['population']==16384 and cert['seed']==821214
 z=load(f,'known','observed','axis_sha256','origin')
 assert str(z['axis_sha256'])==FULL and len(np.unique(z['origin']))==16384
 sm.same(z['known'],x['known']);sm.same(z['observed'],x['tagged'])
 storage={}
 for k in ('site','cover_standard'):
  for suffix in ('','_all'):
   key=k+suffix
   y=load(f,key,key+'_counts');ids=y[key]
   assert ids.shape==(16384,32)
   if not suffix:assert not z['known'][ids].any()
   assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
   counts=y[key+'_counts']
   sm.same(counts,np.stack([np.bincount(v,minlength=20429)for v in ids.T]))
   storage[key]=counts[:12].sum(0).astype('f')
   storage[key+'_rr']=(counts[:12]/np.sqrt(np.arange(1.,13.))[:,None]).sum(0).astype('f')
 for k in ('site_mean','site_sd','cover_standard_mean','cover_standard_sd'):
  y=load(f,k)[k]
  assert np.isfinite(y).all() and y.shape==(20429,)
  storage[k]=y.astype('f')
 return storage,dict(card=BACKGROUND,archive=sha(f),script=cert['code'],rows=16384)

