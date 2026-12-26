"""Combine chemistry-sensitive and background first-study forecasts.

A query and one prior profile as input. No case labels or library statistics.
"""
import numpy as np
SOURCES=('standard','projection','shared','shared_static','time_conditional','time_interaction',
         'biology','closed_shared','recent','change')
MODES=('early','biological','combination','context','rare','challenge','focus','contextual','coupled','conditional',
       'conservative','admit','with_report','paired','reverse','only_background','withheld','alternate')
def take(x,y):return np.take_along_axis(x,y,axis=1)
def order(u,s):
 pos=np.argsort(-s,axis=1,kind='stable')[:,:10]
 return take(u,pos)
def merged(a):
 # Stable distinct union of sorted lists.
 m=np.column_stack([a[k][:,:10]for k in ('early','standard','shared','biology','time_conditional','original','solo','projection')])
 i=np.argsort(m,axis=1,kind='stable')
 s=take(m,i);valid=np.column_stack([np.ones(len(i),bool),np.diff(s,axis=1)!=0])
 choice=np.sort(np.where(valid,i,m.shape[1]),axis=1)[:,:64]
 keep=choice<m.shape[1];x=take(m,choice.clip(max=m.shape[1]-1))
 return x,keep
def relative_ids(u,v):
 matched=(u[:,:,None]==v[:,None])
 return np.where(matched.any(2),matched.argmax(2),v.shape[1])
def vote(i,limit,power=1.):
 return (i<limit)*np.power(1.+i,-power)
def evidence(a,history):
 u,valid=merged(a);search={k:relative_ids(u,v)for k,v in a.items()}
 power={k:vote(x,a[k].shape[1],.93)for k,x in search.items()}
 def w(key):return power[key]
 early=w('early')
 pri=w('shared_static');physical=w('standard');cover=w('projection')
 mean=w('shared');time=w('time_conditional')
 bio=w('biology');annual=w('change');conditional=w('time_interaction')
 joint=w('original');solo=w('solo');st=w('closed_shared')
 h,c=history
 common=h[u]+c[u];attention=np.log1p(common)
 rare=np.clip((7.-attention)/3,0.,1.)
 # "Movement" here means improvement over a ligand-blind prior.
 move=(mean-pri).clip(-.6,.95)
 center=.50*mean+.34*bio+.16*st
 now=.54*time+.33*conditional+.13*annual
 contrast=(mean+.50*bio-.68*pri).clip(-.65,1.)
 specificity=.72*rare+.28*(1.-np.minimum(pri,1.))
 chemistry=(physical*1.15+cover*.35+now*.23)*specificity
 base=.73*early+.18*mean+.065*bio+.06*physical
 both=np.maximum(early,mean)*np.minimum(early,mean)
 related=early+mean+physical+bio
 # High-confidence direct chemistry can challenge the coverage forecast
 # even if coverage suppresses it in several of the correlated mixtures.
 directional=physical*(.55+1.5*early+.33*now)
 transfer=early*(.95+.48*rare)
 lead=.69*transfer+.51*center+.23*directional+.12*move
 advance=.60*transfer+.58*center+.66*directional+.14*move
 report=.60*joint+.40*solo
 f={
  'early':early,'biological':.54*bio+.32*mean+.14*early,'combination':base,
  'context':lead,'rare':transfer+.20*chemistry+.075*now,
  'challenge':advance,'focus':.62*transfer+.85*directional+.21*center+.10*now,
  'contextual':.44*transfer+.78*center+.28*contrast+.29*chemistry,
  'coupled':lead+.42*chemistry+.23*directional,
  'conditional':lead+.43*now+.22*physical,
  'conservative':base+.20*chemistry+.15*contrast,
  'admit':advance+.26*report,
  'with_report':lead+.24*report,
  'paired':.61*transfer+.56*center+.28*contrast+.22*chemistry+.17*both+.26*report,
  'reverse':pri-.15*center-.09*physical,
  'only_background':pri,
  'withheld':.50*transfer+.41*bio+.47*directional+.18*now,
  'alternate':.56*transfer+.73*center+.31*move+.28*directional+.13*joint}
 assert tuple(f)==MODES
 def results(s):
  z=np.where(valid,s,-1.e3);y=order(u,z)
  return y
 out={k:results(v)for k,v in f.items()if k not in ('only_background','reverse')}
 out['only_background']=a['shared_static'][:,:10]
 out['reverse']=a['closed_reverse'][:,:10]
 # Substitute one or two distinct early historical nominations after
 # the head is settled. Keep every other identity in original order.
 for mode in ('early','challenge','context','focus','alternate'):
  a0=out[mode]
  for start in (1,3):
   link=order(u,np.where(valid,report+.18*joint,-1.e3))
   r=interpose(a0,link,start,2)
   out[f'{mode}_open{start}']=r
 return out
def interpose(x,y,start,count):
 joint=np.column_stack([x[:,:start],y[:,:count],x[:,start:]])
 s=np.argsort(joint,axis=1,kind='stable')
 valid=np.column_stack([np.ones(len(x),bool),np.diff(take(joint,s),axis=1)!=0])
 return take(joint,np.sort(np.where(valid,s,joint.shape[1]),axis=1)[:,:10])
def predict(a,history):
 n=len(a['early']);out={}
 for i in range(0,n,896):
  for k,v in evidence({k:z[i:i+896]for k,z in a.items()},history).items():
   out.setdefault(k,[]).append(v.astype('i2'))
 return {k:np.vstack(x)for k,x in out.items()}
