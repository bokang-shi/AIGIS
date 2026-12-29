"""Shared basis and held-inference code for role and contrast calibration.

Inputs are standardized native and historical candidate features. A list
acts on one query. No test source ID, other query or evaluation label enters.
"""
import numpy as np
NATIVE=52
REAL=('ordinary','omission','identity','atlas_multi','atlas_single','context_dense','context_paper')
ROUTES=('anchor','response','chemistry','placebo','ordinary','omission','context_paper','all','rotate','balance')
TASKS=('report','sign','mass','duel','selection','choice')
HINGES=('leader','first','record','anchor','order','mol_log','adjust_log','attention_log','state_log',
     'local_pos','local_neg','support','contact','conflict','measured','nearest','native_gap_0','native_gap_1',
     'historical_molecule_conditional')
DEPTH=18
def indices(columns,arm):
 assert arm in ROUTES and len(columns)==106
 first=NATIVE if arm=='anchor'else NATIVE+2
 keys=list(columns[:first])
 if arm not in ('anchor','response'):
  for role in REAL if arm in ('all','rotate','balance')else (arm,):
   keys.extend([role+'_'+name for name in ('posterior','active','observed','sign')])
 assert len(keys)==len(set(keys))
 return [columns.index(key)for key in keys],[keys.index(key)for key in HINGES if key in keys]
def matrix(x,columns,arm,shuffle):
 cut,hinge=indices(columns,arm)
 assert x.shape[1:]==(DEPTH,len(columns))
 raw=np.take(x,cut,axis=2).astype('d')
 if arm=='rotate':
  assert shuffle.shape==x.shape[:2]
  raw[:,:,54:]=np.take_along_axis(raw[:,:,54:],shuffle[:,:,None],axis=1)
 rank=np.broadcast_to(np.arange(DEPTH),raw.shape[:2])
 hot=(rank[:,:,None]==np.arange(DEPTH-1))
 v=np.take(raw,hinge,axis=-1)
 return np.concatenate([np.ones_like(raw[:,:,:1]),raw,hot,np.abs(v),v*(rank==0)[:,:,None]],2)
def score(x,columns,arm,shuffle,weights):
 x=np.asarray(x);weights=np.asarray(weights)
 result=np.empty((len(x),DEPTH,len(TASKS)),'d')
 for i in range(0,len(x),128):
  s=slice(i,i+128)
  X=matrix(x[s],columns,arm,shuffle[s])
  assert X.shape[2]==weights.shape[1] and weights.shape[0]==len(TASKS)
  result[s]=(X.reshape(-1,X.shape[-1])@weights.T).reshape(X.shape[0],DEPTH,len(TASKS))
 assert np.isfinite(result).all()
 return result
def checked(values):
 # One part per million score bins enable all-row CPU vs GPU replay checks.
 assert np.abs(values).max()<2100.
 return np.rint(values*1.e6).astype('i4')
