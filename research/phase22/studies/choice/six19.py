"""Metrics and allowed input features for six retrospectively reviewed development screens."""
from pathlib import Path
import os,sys,json,hashlib,time
import numpy as np
from types import SimpleNamespace
X=Path(os.environ['XIX'])
SRC=X/'inputs/choiceBCP'
DESC='e6a57cb96fc3d2613d9fdf2206d760f6b7b465eb94972fcf947e3e8fbe9e16cf'
def sha(f):
 with open(f,'rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def save(f,**kw):
 f.parent.mkdir(exist_ok=True,parents=True)
 alt=f.with_name(f.name+'.partial'+str(os.getpid()))
 with alt.open('wb')as h:np.savez_compressed(h,**kw)
 alt.replace(f)
def load():
 p=SRC/'source.npz'
 assert sha(p)==DESC
 with np.load(p,allow_pickle=False)as z:d=SimpleNamespace(**{k:z[k] for k in z.files})
 assert len(d.a)==162821 and len(d.i)==84578
 return d
def totals(d,s,fields=False):
 def win(v):return (v>0).astype('f')+.5*(v==0)
 f=(win(s[d.i]*d.label[d.i]),win(s[d.a]-s[d.b]),win(s[d.a])*win(-s[d.b]))
 if fields:return f
 return np.array([w@x for x,w in zip(f,(d.w,d.sw,d.sw))])
def display(d,s):
 return ' '.join('%.7f'%x for x in totals(d,s))
def unit(a):
 _,iv,c=np.unique(a,return_inverse=True,return_counts=True)
 return (1./len(c))/c[iv.ravel()]
def weights(d,i,rev=False,power=1.):
 a=d.doc[i];w=np.zeros(len(a));group=d.group if rev else d.panel
 for h in np.unique(a):
  r=a==h
  w[r]=unit(group[i[r]])
 w=w**power
 return w/w.sum()
def cut(d,arm,strict='scaffold',power=1.):
 # A repeated drug, achiral parent, radius fingerprint or non-empty scaffold cannot cross.
 test=d.doc==arm;allowed=~np.isin(getattr(d,strict),np.unique(getattr(d,strict)[test]))
 assert not (test&allowed).any() and not np.intersect1d(d.identity[test],d.identity[allowed]).size
 keep=allowed[d.a]&allowed[d.b]
 i=d.i[allowed[d.i]];a=d.a[keep];b=d.b[keep]
 assert np.all(d.doc[a]==d.doc[b]) and np.all(d.label[a]==1) and np.all(d.label[b]==-1)
 return SimpleNamespace(i=i,a=a,b=b,test=np.flatnonzero(test),w=weights(d,i,False,power),sw=weights(d,a,True,power))
def scores(d,scope='basic'):
 # Only Phase XV/XVI historic-model margins and features built from historical training.
 # Exclude comparator outputs, exposure to this screen, current target labels and cohort metadata.
 f=vars(d)
 h={k:v for k,v in f.items() if k in ('margin_ordinary','margin_base','margin_same__prior','margin_General',
    'margin_contrast_standard','margin_contrast_residual_standard','margin_contrast_association','margin_contrast_observation','margin_contrast_pair_active',
    'margin_contrast_pair_modulated','margin_contrast_pair_coupled','margin_contrast_target_coupled','margin_nodiff_standard','margin_relative_standard',
    'pool_count','pool_contrast_standard_remove_specific','pool_General_addition','pool_baseline')}
 sides={};cond={'endpoint':d.ep.astype('f'),'kinase':d.kind_kinase.astype('f'),'gpcr':d.kind_gpcr.astype('f')}
 for k,v in f.items():
  if k.startswith('predict_'):
   sides[k]=v
   h[k]=v[:,0]-v[:,1]
 if scope!='basic':
  for k,v in f.items():
   if k.startswith('hist_')and k not in ('hist_profile_null','hist_permute','hist_strict_permuted','hist_permuted'):
    if scope!='full' and k[5:] not in ('count','pos','neg','both','prevalence','class','match','slope','case','adaptive','full','article_only','patent_only','sources'):continue
    h[k]=v
  routes={'own':['own'],'sibling':['own','biology','strict'],'sham':['own','permuted','strict_permuted'],
        'full':['own','biology','site','profile','observed','strict','article','patent']}[scope]
  for r in routes:
   j=d.routes.tolist().index(r)
   for col in ('pos','weak','prior','mean','positive','negative','nblocks','peak','mass','close','effective','reliability','topgap','ratio','classridge','slope','harddose','match'):
    m=d.scores[:,j,d.fields.tolist().index(col)][d.maps.T]
    name=r+'_'+col
    h[name]=m[:,0]-m[:,1];sides[name]=m
  cond['closeness']=d.nearest.astype('f')
  # Direct historical labels at identical radius fingerprints are reserved for a separate overlap audit.
 return h,sides,cond
def design(d,scope='basic',nonlinear=False):
 h,sides,cond=scores(d,scope)
 # Odd quantities flip sign on exchange. Only include even quantities as context.
 even=dict(cond)
 for k in ('margin_ordinary','margin_General','margin_contrast_standard','pool_count'):
  even['abs_'+k]=np.abs(h[k])
 for k,v in sides.items():
  if k.startswith(('predict_','own_')):
   even[k+'_mean']=v.mean(1)
   even[k+'_spread']=abs(v[:,0]-v[:,1])
 if nonlinear:
  a=np.column_stack(list(h.values())).astype('f')
  b=np.column_stack(list(even.values())).astype('f')
  assert np.isfinite(a).all()and np.isfinite(b).all()
  return a,b,list(h)+list(even)
 for k in ('margin_ordinary','margin_base','margin_General','margin_contrast_standard','pool_count','predict_absolute','predict_relative'):
  v=h[k]
  h['sat_'+k]=np.tanh(v)
  for c in ('endpoint','gpcr','kinase','abs_margin_ordinary','abs_pool_count','own_mass_mean','own_peak_mean','closeness'):
   if c in even:h[k+'*'+c]=v*np.tanh(even[c]-.5)
 return np.column_stack(list(h.values())).astype('f'),list(h)
def source_controls(d):
 return dict(BCP=d.prior,BCP_exposure=d.pool_contrast_standard_addition,ordinary=d.margin_ordinary,
        PPB3=d.ppb3,PPB4=d.ppb4,General=d.margin_General,projected_no_recipient=d.pool_baseline)
if __name__=='__main__':
 d=load()
 for k,x in source_controls(d).items():print(k,display(d,x))
