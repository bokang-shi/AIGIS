"""Small historical clock for query-local ligand/receptor search.
No access to calendar test panels, labels, or other users' queries.
"""
from pathlib import Path
import numpy as np
from paths18 import sha,read
HIST='61d5ab3a45660bd8fd17b13b8808de6b9bb761d5b24bea791616c634fed9bd44'
FORECAST='89c306c54cf8bedc213580be66e643672deea42cf6c1d204a59151a5496da1da'
class Timeline:
 def __init__(self,hist,forecast,known):
  if sha(hist)!=HIST or sha(forecast)!=FORECAST:raise ValueError('Historical projection clock digest')
  self.x=read(hist,'site_mean','site_sd','cover_standard_mean','known')
  y=read(forecast)
  if str(y['prior'])!=HIST or not np.array_equal(known,y['known']) or not np.array_equal(known,self.x['known']):
   raise ValueError('Support map or historical date mismatch')
  self.receivers=np.flatnonzero(~known)
  self.closed=y['closed']
  self.history=dict(history=HIST,forecast=FORECAST,clock=sha(Path(__file__)))
 def predict(self,site,coverage):
  n=len(site)
  if site.shape!=coverage.shape or site.shape!=(n,20429) or not 1<=n<=256:raise ValueError('Expected one to 256 molecules on the full axis')
  def rank(x,k=12):
   if not np.isfinite(x).all():raise ArithmeticError('Invalid structural evidence')
   ix=self.receivers
   # Stable descending with deterministic axis position for ties.
   return ix[np.argsort(-x[:,ix],axis=1,kind='stable')[:,:k]].astype('i2')
  u=self.x['site_mean'];v=self.x['cover_standard_mean'];sd=self.x['site_sd']
  static=rank((u+.85*v)[None])
  pr=v+.28*(coverage-v);joint=(u+.28*(site-u))+.85*pr
  timed=(.50*((site-u)/sd)+.50*coverage)+.72*self.closed
  return dict(standard=rank(site),projection=rank(pr),shared_static=np.broadcast_to(static,(n,12)).copy(),
       shared=rank(joint,184),time_conditional=rank(timed,184))
