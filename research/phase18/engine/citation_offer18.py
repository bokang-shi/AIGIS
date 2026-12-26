"""Dynamic nominations over the complete unmeasured risk set.

Every feature for a row depends only on that row and the dated archive.
No query outcomes are used in this program.
"""
from citation_prior18 import *
from scipy.special import expit
FORECAST=DAYS[2:]+list(LATE)
FPINS={'offaxis':'f3c64a0ad20fba1acfba035f4da6ec876a818780eb63c991b0ec28aaefd9905f',
       'supported_late':'1961634b30745257e62eb27be3a2ea7f5473de07516784c223355177c133489b'}
K=184;UNION=154
def clock(date):
 rec=verified('cite_prior_'+date,False);f=prior_path(date)
 assert rec['files'][str(f.relative_to(R))]==sha(f)
 return read(f)
def molecular(k):
 if k in DAYS:
  ids=foundation(k+'/episodes','queries')['queries']
  p=D/'molecule.npy';f=D/'prints.npy'
  assert sha(p)==DENSE and sha(f)==FIVE
  return np.load(p,mmap_mode='r')[ids],np.load(f,mmap_mode='r')[ids],ids
 p=I/'evaluation'/(k+'_features.npz');f=I/'evaluation'/(k+'.npz')
 assert sha(p)==FPINS[k]and sha(f)==LATE[k]
 x=read(p,'molecule')['molecule'];b=read(f,'five')['five'];assert len(x)==len(b)
 return x,b,np.arange(len(x))
SCALE=3072
def bounded(x):
 # Exact lattice products. Every partial sum is below 2**24 by the
 # Cauchy-Schwarz bound, regardless of which SGEMM microkernel is used.
 v=np.rint(x.astype('d')*SCALE).astype('f')
 norm=(v.astype('d')**2).sum(1)
 assert norm.max()<2**24 and np.isfinite(v).all()
 return np.ascontiguousarray(v)
def stable_encode(x,fp,meta):
 # Use a fixed reduction for the narrow whitening transform as well.
 def normalize(a):
  a=np.ascontiguousarray(a,dtype='d')
  return a/np.sqrt((a*a).sum(1,keepdims=True)).clip(1.e-8)
 a=normalize(((x.astype('d')-meta['mean'])/meta['sd']).clip(-4.,4.))
 b=normalize(sketch(fp))
 u=np.column_stack([a*.8,b*.6])-meta['mu']
 z=np.einsum('ij,jk->ik',u,meta['whiten'].astype('d'),optimize=False)
 return bounded(normalize(z))
def setup(date):
 query=models(date);a=query('reference')
 prior=clock(date);risk=prior.pop('risk')
 assert np.array_equal(np.flatnonzero(risk),a['unknown'])
 live=a['mask'][a['unknown']];w=len(live)
 p={k:prior[k][a['unknown']] for k in RECIPES}
 if not live.all():
  for x in p.values():x[~live]=np.median(x[live])
 p={k:x.astype('f') for k,x in p.items()}
 proto={name:bounded(query(name,'prototype')['prototype'].reshape(-1,WIDTH))for name in CHANNELS}
 assert all(x.shape==(3*w,WIDTH)and np.isfinite(x).all()for x in proto.values())
 return SimpleNamespace(date=date,meta=a,live=live,ids=a['unknown'],prior=p,proto=proto)
def top(x,k=K):
 # Exact cutoff and deterministic row-identifier rule for ties, including
 # the substantial zero-score block in citation-only profiles.
 i=np.argpartition(-x,k,axis=1)[:,:k]
 edge=np.take_along_axis(x,i,1).min(1)
 for j in np.flatnonzero((x>=edge[:,None]).sum(1)>k):
  better=np.flatnonzero(x[j]>edge[j]);same=np.flatnonzero(x[j]==edge[j])
  i[j]=np.r_[better,same[:k-len(better)]]
 i.sort(1)
 k=np.argsort(-np.take_along_axis(x,i,1),axis=1,kind='stable')
 return np.take_along_axis(i,k,1)
def standard(z,live):
 # This normalisation runs across proteins, never across input molecules.
 avg=z[:,live].mean(1,keepdims=True,dtype='d').astype('f')
 sd=z[:,live].std(1,keepdims=True,dtype='d').astype('f').clip(.007)
 return ((z-avg)/sd).clip(-5.,9.)
def distinct(items):
 h=np.stack(items,axis=2).reshape(len(items[0]),-1)
 idx=np.argsort(h,axis=1,kind='stable')
 ordered=np.take_along_axis(h,idx,axis=1)
 mask=np.column_stack([np.ones(len(h),bool),np.diff(ordered,axis=1)!=0])
 keep=np.sort(np.where(mask,idx,h.shape[1]),axis=1)[:,:UNION]
 assert (keep<h.shape[1]).all()
 u=np.take_along_axis(h,keep,axis=1)
 assert np.all(np.diff(np.sort(u,1),axis=1)>0)
 return u
def arm(state,molecules):
 prior=state.prior;n=len(molecules);length=len(state.ids)
 def broad(x):return np.broadcast_to(x[None],(n,len(x)))
 fields={};ranks={}
 def add(key,a):ranks[key]=top(a)
 for k,x in prior.items():add('attention_'+k,broad(x))
 for key,v in state.proto.items():
  # Quantize evidential dot products for stable CPU batch and scalar
  # arithmetic. Ties are settled by the registered receptor row.
  sim=(molecules@v.T).reshape(n,length,3)
  sim=np.rint(sim*(8192./(SCALE**2)))/8192.
  active=standard(sim[:,:,0],state.live)
  observed=standard(sim[:,:,1],state.live)
  sign=standard(sim[:,:,2],state.live)
  for suffix,x in zip(REACTIONS,[active,observed,sign]):fields[key+'_'+suffix]=x
  s=.65*active+.20*observed+.15*sign
  fields[key+'_score']=s
  add(key,s)
  add(key+'_shared',.78*s+broad(prior['structured']))
  if key in ('fused','structured'):
   add(key+'_context',.78*s+broad(prior['rich']))
   add(key+'_assay',observed)
   add(key+'_contrast',.64*active+.36*sign)
   add(key+'_sign',sign)
 big=distinct([ranks[name]for name in ['fused_context','fused','structured','language','citation',
   'structured_shared','language_shared','fused_sign','deranged_shared','attention_rich','attention_structured']])
 arr={k:np.take_along_axis(x,big,1)for k,x in fields.items()}
 arr.update({'prior_'+k:x[big]for k,x in prior.items()})
 for k in ['fused_context','fused','structured','language','citation','structured_shared','fused_assay']:
  v=fields['fused_score']+broad(prior['rich'])/.78 if k=='fused_context'else (
     fields['structured_score']+broad(prior['structured'])/.78 if k=='structured_shared'else (
        fields['fused_assay']if k=='fused_assay'else fields[k+'_score']))
  arr['offset_'+k]=np.take_along_axis(v,big,1)-v.max(1,keepdims=True)
 cols=np.asarray(list(arr))
 tensor=np.stack(list(arr.values()),axis=2).astype('f2')
 assert np.isfinite(tensor).all()
 return state.ids[big].astype('i2'),tensor,cols,{k:state.ids[v].astype('i2')for k,v in ranks.items()}
def classify(state,x,fp,ids,batch=128):
 assert 0<batch<=128
 out={};t=time.time();n=len(x)
 for i in range(0,n,batch):
  sl=slice(i,i+batch);size=len(ids[sl])
  # Pad the arithmetic independently of biological context. Singleton
  # matrix-vector kernels otherwise use a different reduction order.
  pad=np.arange(128)%size
  chem=stable_encode(x[sl][pad],fp[sl][pad],state.meta)
  a,y,cols,ranks=arm(state,chem)
  a,y=a[:size],y[:size];ranks={k:v[:size] for k,v in ranks.items()}
  row={'ids':a,'features':y,**{'top_'+k:v for k,v in ranks.items()}}
  for k,v in row.items():
   if not i:out[k]=np.empty((n,*v.shape[1:]),v.dtype)
   out[k][sl]=v
  if i%4096==0:stamp('rows',i,n,round(time.time()-t,2))
 out['cols']=cols;out['origin']=ids
 return out
def validate(state,x,fp,ids):
 ix=np.unique(np.linspace(0,len(x)-1,11,dtype='i4'))
 ix=np.r_[ix,ix[[0,3,2]]];ix=ix[::-1]
 a=classify(state,x[ix],fp[ix],ids[ix])
 b=classify(state,x[ix],fp[ix],ids[ix],batch=1)
 assert np.array_equal(a['ids'][0],a['ids'][11])
 checks={}
 for k,y in a.items():
  if k.startswith('top_')or k=='ids':
   errors=int((y!=b[k]).sum())
   recall=np.array([len(set(o)&set(v))/len(o)for o,v in zip(y,b[k])])
   checks[k]=[errors,float(np.min(recall))]
   assert errors==0,(k,checks[k])
  elif k=='features':np.testing.assert_array_equal(y,b[k])
 return checks
def path(k):return O/'citations/lattice'/(k+'.npz')
def predict(k,smoke=False):
 tag='cite_lattice_'+k
 if (J/(tag+'.json')).exists()and not smoke:verified(tag);return
 date=k if k in DAYS else LAST;t=time.time()
 state=setup(date);x,fp,ids=molecular(k);test=validate(state,x,fp,ids)
 stamp('smoke',k,test,round(time.time()-t,2))
 if smoke:return
 out=classify(state,x,fp,ids)
 assert out['ids'].shape==(len(ids),UNION)
 f=path(k);save(f,**out)
 done(tag,[f],source=sha(Path(__file__)),fit=sha(J/('cite_fit_'+date+'.json')),prior=sha(J/('cite_prior_'+date+'.json')),
    date=date,panel=k,scale=SCALE,terms=PIN[date],n=len(ids),rows=len(state.ids),singleton=test,seconds=time.time()-t)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--panel',choices=FORECAST);p.add_argument('--probe',action='store_true')
 a=p.parse_args()
 with threadpool_limits(TH):predict(a.panel or FORECAST[SLOT-1],a.probe)
