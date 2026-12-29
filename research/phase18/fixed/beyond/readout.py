"""Pairwise diagnosis of new frozen scores. Never used as fitted features."""
from score import *
from winner_axis18 import gain
class Gallery:
 def __init__(self,z):
  self.bank=z['packed']
  n=z['queries'];p=np.repeat(z['pairs'],np.diff(z['ptr']))
  self.keys=p.astype('i8')*N+n
  assert np.all(np.diff(self.keys)>0)and self.bank.shape==(DEPTH,len(p))
 def ids(self,q,left,right):
  a=np.minimum(left,right).astype('i8');b=np.maximum(left,right).astype('i8')
  k=(a*TGT+b)*N+q
  p=np.searchsorted(self.keys,k)
  p=np.minimum(p,len(self.keys)-1)
  return np.where(self.keys[p]==k,p,-1).astype('i4')
 def get(self,idx,names):
  assert np.min(idx,initial=0)>=0
  if isinstance(names,str):return self.bank[SCHEMA.index(names),idx].astype('f')/GRID
  return {name:self.get(idx,name)for name in names}
def decoding(z):
 # p is the difference in active fractions and h is an additional numeric
 # direction. Missing magnitudes add no numeric evidence.
 vals={}
 def field(label,x):return z[label+'_'+x].astype('d')
 for method in LABELS:
  active=field(method,'a')-field(method,'b')
  sign=field(method,'da')-field(method,'db')
  gap=field(method,'gap')
  vals[method]=.80*active+.10*sign+.20*gap
  vals[method+'_binary']=active
  if method not in LABELS[:2]:vals[method+'_reversal']=field(method,'reversal')
 return vals
def coverage(a,x):
 _,p,native,ok=slate();i,j=np.triu_indices(p.shape[1],1)
 q=np.flatnonzero(ok);left=np.repeat(i[None,:],len(q),axis=0);right=np.repeat(j[None,:],len(q),axis=0)
 first=left==0;labels0=labels(a,p)
 y=labels0[q[:,None],i];z=labels0[q[:,None],j]
 lefttarget=p[q[:,None],i];righttarget=p[q[:,None],j]
 key=x.ids(q[:,None],lefttarget,righttarget)
 orient=np.where(lefttarget<righttarget,1,-1)
 source=np.where(key>=0,x.get(key.clip(0),'reversible'),0)
 peak=np.where(key>=0,x.get(key.clip(0),'peak'),0.)
 available=key>=0
 assert available.sum()==356613 and np.any(available,1).sum()==18172
 gain0=gain(labels0,a['n'])[q]
 out=[]
 for scope,m in [('all',np.ones_like(key,bool)),('available',available),('reversal',source>0),
                 ('close',available&(peak>=.5)),('distant',available&(a['sim'][q,None]<.5))]:
  informative=m&((y*z)<0)
  wrong=m&first&(y<=0)&(z>0)
  actual=wrong&(y<0)
  points=np.where(actual[:,:9],gain0,0).max(1).sum()
  any0=np.where(wrong[:,:9],gain0,0).max(1).sum()
  out.append(dict(scope=scope,cells=int(m.sum()),queries=int(np.any(m,axis=1).sum()),
   measured_both=np.count_nonzero(m&(y*z!=0)),mixed_pairs=informative.sum(),mixed_queries=informative.any(1).sum(),
   both_signs_first=(informative&first).sum(),weak_incorrect_first=actual.any(1).sum(),incorrect_first=wrong.any(1).sum(),
   recoverable_first_points=any0,recoverable_weak_first_points=points,weak_only_ceiling=FROZEN+points/18164.))
 table('coverage',out)
 r,k=np.where(available&(y*z<0))
 pos=orient[r,k]
 left=lefttarget[r,k].astype('i4');right=righttarget[r,k].astype('i4')
 targets=np.minimum(left,right)*TGT+np.maximum(left,right)
 q0=q[r];truth=np.where(y[r,k]>0,pos,-pos)
 meta=dict(query=q0,target=targets,choice=pos,first=first[r,k],distant=a['sim'][q0]<.5,peak=peak[r,k],truth=truth,positions=k)
 vals=x.get(key[r,k],SCHEMA)
 return vals,meta
def accuracy(values,truth):
 return .5+.5*np.sign(values*truth)
def calculate(values,meta,a):
 keys=decoding(values)
 keys['delivered']=meta['choice']
 truth=meta['truth'];q=meta['query'];grp=a['groups'][q]
 table0={k:accuracy(v,truth)for k,v in keys.items()}
 for suffix in ('','_binary','_reversal'):
  names=['null'+str(i)+suffix for i in range(UPDATES)]
  table0['scramble'+suffix]=np.mean([table0[k]for k in names],0)
 rows=[]
 reversal=values['reversible']>0.
 for scope,m in [('available',np.ones(len(q),bool)),('first',meta['first']),('reversal',reversal),('strong',meta['peak']>=.5),
    ('distant',meta['distant']),('reversal_far',reversal&meta['distant']),('numeric',values['quantitative']>=.50),
    *[(f'fold{k}',a['fold'][q]==k)for k in range(4)]]:
  tests=[('local','scramble'),('local','programme'),('programme','prior'),('local','delivered'),
         ('local','local_binary'),('local_binary','scramble_binary'),('local_reversal','scramble_reversal')]
  for new,old in tests:
   cur,prev=table0[new],table0[old]
   r=m if not new.endswith('_reversal')else m&reversal
   if not r.any():continue
   count=np.bincount(q[r],minlength=N)
   w=1./count[q[r]]
   def macro(v):return float(np.average(v[r],weights=w))
   delta,lo,hi=ci((cur-prev)[r],grp[r])
   gains=np.bincount(q[r],(cur-prev)[r]*w,minlength=N)
   d,lower,upper=ci(gains[count>0],a['groups'][count>0]);near=macro(cur)-macro(prev);assert abs(d-near)<1.e-10
   rows.append(dict(scope=scope,method=new,reference=old,n=r.sum(),queries=(count>0).sum(),groups=np.unique(grp[r]).size,
    accuracy=cur[r].mean(),control=prev[r].mean(),delta=delta,low=lo,high=hi,per_query=macro(cur),per_query_control=macro(prev),
    query_delta=d,query_low=lower,query_high=upper,improved=(cur[r]>prev[r]).sum(),lost=(cur[r]<prev[r]).sum()))
 table('accuracy',rows)
 return keys
def paired_auc(keys,meta,a):
 # Compare two development molecules with opposite selectivity for the
 # same target pair. Canonical orientation alone cannot win these contrasts.
 q=meta['query'];t=meta['target'];y=meta['truth'];idx=np.argsort(t,kind='stable')
 ptr=np.r_[0,np.flatnonzero(np.diff(t[idx]))+1,len(idx)]
 truth=[]
 for i,j in zip(ptr[:-1],ptr[1:]):
  s=idx[i:j];left=s[y[s]>0];right=s[y[s]<0]
  if len(left)and len(right):
   truth.append((np.repeat(left,len(right)),np.tile(right,len(left))))
 assert truth
 li=np.concatenate([y[0]for y in truth]);ri=np.concatenate([y[1]for y in truth])
 assert np.all(y[li]==1)and np.all(y[ri]==-1)and np.array_equal(t[li],t[ri])
 same=a['groups'][q[li]]==a['groups'][q[ri]]
 acc={name:.5+.5*np.sign(v[li]-v[ri]) for name,v in keys.items()}
 for suffix in ('','_binary','_reversal'):
  acc['scramble'+suffix]=np.mean([acc['null'+str(i)+suffix]for i in range(UPDATES)],axis=0)
 comparisons=[]
 for scope,m in [('all',np.ones(len(li),bool)),('distinct_group',~same),('same_group',same),
     ('both_distant',meta['distant'][li]&meta['distant'][ri])]:
  f,g=np.unique(t[li[m]],return_inverse=True);g=g.ravel()
  assay=np.bincount(g)
  tests=[('local','scramble'),('local','programme'),('programme','prior'),('local','delivered'),
           ('local','local_binary'),('local_binary','scramble_binary'),('local_reversal','scramble_reversal')]
  for new,old in tests:
   nv=np.bincount(g,weights=acc[new][m])/assay
   ov=np.bincount(g,weights=acc[old][m])/assay
   if new=='local_reversal':continue
   d,lo,hi=ci(nv-ov,f)
   comparisons.append(dict(scope=scope,method=new,reference=old,contrasts=m.sum(),receptor_pairs=len(f),
      molecules=len(np.unique(q[np.r_[li[m],ri[m]]])),macro=nv.mean(),control=ov.mean(),delta=d,low=lo,high=hi,
      micro=acc[new][m].mean(),micro_control=acc[old][m].mean(),reversal_pairs=(nv>ov).sum(),losses=(nv<ov).sum()))
 table('pair_auc',comparisons)
def main():
 packet=Gallery(load_scores())
 assert sha(BANK/'bank_later.npz')==BENCH_HASH['bank_later.npz']
 a=bank()
 vals,meta=coverage(a,packet)
 keys=calculate(vals,meta,a)
 paired_auc(keys,meta,a)
 scorecards('readout',[LOG/(n+'.tsv')for n in ('accuracy','pair_auc','coverage')],scoring=sha(CARD),
  readout=sha(Path(__file__)),benchmark=BENCH_HASH['bank_later.npz'],policy='observed__enter',eligible=18232)
 print('eligible measured directional comparisons',len(meta['query']),host())
if __name__=='__main__':main()
