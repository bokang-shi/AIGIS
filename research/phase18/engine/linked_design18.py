"""Historical nominations, source separation, and per-query competition features."""
from linked_aux18 import *
# All native features are present only on the common, 64-position shortlist.
# No future label, catalogue row or study identifier is a descriptor.
MODES={'direct':(64,'none','none'),'reports':(64,'reports','reports'),
 'signed':(64,'signed','reports'),'pharma':(64,'reports','signed'),'both':(64,'signed','signed'),
 'open_reports':(160,'reports','reports'),'open_signed':(160,'signed','reports'),
 'open_pharma':(160,'reports','signed'),'open_both':(160,'signed','signed'),
 'primary':(112,'signed','none')}
BASE='count active_count weak_count fingerprint focused morgan best_view dense mixture near_active near_weak mix_active mix_weak local local_fraction local_n soft soft_fraction sharp sharp_fraction deviation distinct vote mean_degree weak_contrast'.split()
ANON='count exact_fraction binding_fraction nearest morgan view blend mean deviation centered evidence effective local_exact local_binding recent burden ic50 present'.split()
def inputs(k,mode):
 m=MODES[mode][0];path0=k+'/molecular'if k in DAYS else'2023_05/'+k
 x=foundation(path0,'origin','x','ids','cols');assert x['cols'].tolist()==BASE
 if m==112:
  proof=verified('linked_scan_'+k);assert proof['program']==provenance()
  z=read(path(k));z['signed']=z.pop('features');z['unique']=np.ones(z['ids'].shape,bool)
 elif mode=='direct':
  z=dict(origin=x['origin'],ids=x['ids'],unique=np.ones(x['ids'].shape,bool),cols=np.array(COLS))
 else:
  proof=verified('linked_aux_'+k);assert proof['program']==auxprov()
  z=read(auxpath(k))
 assert z['cols'].tolist()==COLS and np.array_equal(x['origin'],z['origin'])and np.array_equal(z['ids'][:,:64],x['ids'])
 return {key:arr[:,:m]for key,arr in z.items()if key not in ('cols','origin','rec')}|dict(x=x['x'],origin=x['origin'])
def field(d,mode,sl):
 m,sa,sb=MODES[mode];ok=d['unique'][sl];ids=d['ids'][sl]
 n=len(ids);assert ok.shape==(n,m)
 def view(z,keys):return {v:z[:,:,i]for i,v in enumerate(keys)}
 def extend(z):
  if z.shape[1]==m:return z
  x=np.zeros((n,m),np.float32);x[:,:z.shape[1]]=z;return x
 def lift(z):
  top=np.max(np.where(ok,z,-np.inf),axis=1,keepdims=True)
  return (z-top,np.broadcast_to(top,(n,m)))
 x=d['x'][sl].astype('f');b=view(x,BASE)
 features={'old_'+key:extend(v)for key,v in b.items()}
 seen=np.broadcast_to(np.arange(m)<64,(n,m))
 features['native']=seen
 for key in ('fingerprint','mixture','near_active','mix_active','local','distinct'):
  v=b[key];peak=v.max(1,keepdims=True)
  features['old_'+key+'_peak']=np.broadcast_to(peak,(n,m))
  features['old_'+key+'_offset']=extend(v-peak)
 features['native_selective']=extend(b['mix_active']-b['mix_weak'])
 features['native_tuned']=extend(b['mix_active']-.027*b['active_count'])
 for tag,short,kind in [('signed','s_',sa),('response','r_',sb)]:
  if kind=='none':continue
  a=view(d[tag][sl].astype('f'),COLS)
  keys=COLS if kind=='signed'else ANON
  features.update({short+key:a[key]for key in keys})
  for key in (['blend','centered','evidence']+(['positive','negative']if kind=='signed'else[])):
   features[short+key+'_gap'],features[short+key+'_peak']=lift(a[key])
  features[short+'shift']=a['nearest']-features['old_fingerprint']
  features[short+'relative']=a['count']-features['old_count']
  features[short+'agree']=a['nearest']*features['old_fingerprint']
  features[short+'tuned']=a['blend']-.031*a['count']
  if kind=='signed':
   features[short+'adjusted']=a['positive']-.033*a['positives']
   features[short+'reinforce']=a['positive']*features['old_near_active']
   features[short+'conflict']=a['negative']*features['old_near_active']+a['positive']*features['old_near_weak']
   features[short+'counter']=a['positive']-features['old_near_active']
   features[short+'density']=a['conditional_active']*a['signed_fraction']*a['blend']
 if sa==sb=='signed':
  features['reinforcement']=features['s_positive']*features['r_positive']
  features['antagonistic']=features['s_contrast']*features['r_contrast']
  features['response_excess']=features['r_positive']-features['s_positive']
 mat=np.stack(list(features.values()),axis=-1,dtype='f')
 assert np.isfinite(mat).all()
 return mat,list(features)
def get_labels(k):
 assert k in DAYS
 a=foundation(k+'/episodes','queries','pair','receptor','sign','novel','papers','first')
 return dict(q=a['pair'],t=a['receptor'],y=a['sign'],origin=a['queries'],novel=a['novel'],papers=a['papers'])
def join(d,z):
 assert np.array_equal(d['origin'],z['origin'])
 n=len(d['ids']);q=z['q'];v=z['y'];assert q.min()>=0 and q.max()<n and np.isin(v,[-1,0,1]).all()
 pairs=np.int64(q)*N+z['t']
 assert len(np.unique(pairs))==len(pairs)
 # −2 unreported, −1 contradictory, 0 measured weak, 1 measured active.
 lab=np.full(d['ids'].shape,-2,'i1')
 i,j=np.where((d['ids'][q]==z['t'][:,None])&d['unique'][q])
 lab[q[i],j]=v[i]
 assert len(i)==np.count_nonzero(lab!=-2)
 return lab
def itraining(k,d,mode,cap=None,seed=20261226):
 z=get_labels(k);y=join(d,z)
 n=len(y)if cap is None else min(len(y),cap)
 rng=np.random.default_rng(seed+DAYS.index(k));width=y.shape[1]
 for i in range(0,n,768):
  sl=slice(i,min(n,i+768));a=y[sl];x,names=field(d,mode,sl);mask=d['unique'][sl]
  # Keep the first six direct nominations, all measured pairs, and within
  # each row sample other native and supplemental nominations uniformly.
  # Exposures are for observed-positive retrieval, never weak supervision.
  p=np.broadcast_to(np.where(np.arange(width)<6,1.,np.where(np.arange(width)<64,10/58,8/96)),a.shape)
  p=np.where(a!=-2,1.,p)
  retain=mask&(rng.random(a.shape)<p)
  q,j=np.where(retain)
  yield (x[q,j],a[q,j],(1./p[q,j]).astype('f'),np.bincount(q).astype('i4'),names)

