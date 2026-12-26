"""Development-only grouped outcomes for fixed-catalogue retests, never used in inference."""
from pathlib import Path
import os,sys,time,csv,json,hashlib,io
import numpy as np
from scipy.special import expit,log_expit
from scipy.stats import t as student

HERE=Path(__file__).resolve().parent
ON_CX3='RUN' in os.environ and 'BEN' in os.environ and 'CZ' in os.environ
R=Path.home()/'Documents/Ballester-runtime/aigis'
R16=R/'phase16_2026-12-20/core';T=R/'phase17_2026-12-20';C=T/'core';G=C/'rotation';U=C/'gates/adapt_views'
B=R/'phase18_2026-12-25/fixed'
if ON_CX3:
 RUN=Path(os.environ['RUN'])
 OUT=RUN/'results/fixed';MODELS=RUN/'models/fixed';REPORT=RUN/'reports/fixed'
 BANK=Path(os.environ['BEN'])/'inputs';STAGES=Path(os.environ['CZ'])/'results/stages.npz'
else:
 sys.path.insert(0,str(Path.home()/'Documents/AIGIS/src'))
 OUT=B;MODELS=B/'models';REPORT=HERE/'reports';BANK=B;STAGES=B/'stages.npz'
for x in [OUT,MODELS,REPORT]:x.mkdir(parents=True,exist_ok=True)
THREADS=int(os.environ.get('THREADS','4'));SLOT=int(os.environ.get('SLOT','1'))
N=18324; TGT=2637;ALL=21856;REF='adapt_views'
def log(*a):print(time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()),*a,flush=True)
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p,*keys):
 with np.load(p,allow_pickle=False)as f:return {k:f[k]for k in (keys or f.files)}
def atomic(p,writer):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
 temp=p.with_name(p.name+f'.part.{os.getpid()}')
 with temp.open('wb')as f:writer(f)
 temp.replace(p)
def put(p,**vals):atomic(p,lambda f:np.savez(f,**vals))
def jwrite(p,obj):
 def default(x):
  if isinstance(x,np.generic):return x.item()
  raise ValueError(type(x))
 data=json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=1,default=default,sort_keys=True)+'\n'
 atomic(p,lambda f:f.write(data.encode()))
def table(name,rows):
 rows=list(rows);assert rows
 s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
 w.writeheader();w.writerows(rows);p=REPORT/(name+'.tsv');atomic(p,lambda f:f.write(s.getvalue().encode()));return p
def done(name,paths,**fields):
 record={'time_utc':time.strftime('%FT%TZ',time.gmtime()),'release':os.environ.get('REL','local'),'job':os.environ.get('PBS_JOBID','local'),'files':{str(Path(p).name):sha(p)for p in paths},**fields}
 jwrite(REPORT/(name+'.json'),record)
def validate(x,eligible,*,pad=False):
 assert x.dtype.kind in 'iu' and x.ndim==2
 assert np.all(x>=(-1 if pad else 0))and np.all(x<TGT)and np.all(eligible[x[x>=0]])
 s=np.sort(x,1);assert not ((s[:,:-1]==s[:,1:])&(s[:,:-1]>=0)).any()
def take(m,x):return np.take_along_axis(m,x,axis=1)
def labels(a,x):return np.where(x>=0,take(a['signed'],x),0)
def bank(pooled=False):
 path=BANK/('bank_dev.npz' if pooled else 'bank_later.npz')
 a=read(path,'q','bank','fold','ok','pos','neg','groups','sim','family','sparse','rank_original','rank_review','rank_full')
 n=ALL if pooled else N
 assert len(a['q'])==n and np.array_equal(a['q'],np.arange(n))and np.array_equal(a['bank'],a['q']>=N)
 assert len(a['ok'])==TGT and a['ok'].sum()==2117
 assert np.unique(np.stack((a['groups'],a['fold']),axis=1),axis=0).shape[0]==np.unique(a['groups']).size
 assert not np.intersect1d(a['pos'],a['neg']).size
 y=np.zeros((n,TGT),np.int8)
 y.flat[a['pos']]=1;y.flat[a['neg']]=-1
 assert np.count_nonzero(y)==len(a['pos'])+len(a['neg'])
 a['n']=np.count_nonzero(y==1,axis=1);a['nw']=np.count_nonzero(y==-1,axis=1)
 a['signed']=y;a['orig']=a['rank_original']
 assert np.count_nonzero(a['n'])==(18164 if pooled else 14632)
 assert a['n'].sum()==(23253 if pooled else 18128)
 assert a['nw'].sum()==(14172 if pooled else 13099)
 return a
def metrics(a,x):
 assert x.shape==(len(a['q']),10)
 validate(x,a['ok'])
 y=labels(a,x);b=y>0;hits=b.sum(1);p=a['n'].clip(1)
 # Pair preference for active vs weak within each molecule; two absences tie.
 weak=(y<0).sum(1)
 both=a['n']*a['nw']
 win=(b*(a['nw'][:,None]-(y<0).cumsum(1))).sum(1)
 tie=(a['n']-hits)*(a['nw']-weak)
 return {'map10':(b*b.cumsum(1)/np.arange(1,11)).sum(1)/p,'hit1':b[:,0]*1.,'recall10':hits/p,'active':hits,'weak':weak,'weak1':1.*(y[:,0]<0),'choice':(win+.5*tie)/both.clip(1),'sparse':(b&a['sparse'][x]).sum(1)}
def ci(x,g,count=False):
 x=np.asarray(x,float)
 if not len(x):return (None,None,None)
 _,index=np.unique(g,return_inverse=True);m=x.mean();u=np.bincount(index.ravel(),weights=x-m)
 s=len(x)if count else 1.;k=len(u)
 if k<2:return m*s,None,None
 hw=student.ppf(.975,k-1)*np.sqrt((k/(k-1))*np.dot(u,u))/len(x)
 return m*s,(m-hw)*s,(m+hw)*s
def row(a,name,x,reference=None,scope='all',mask=None,refname=REF):
 base=a['orig']if reference is None else reference
 sub=np.ones(len(x),bool)if mask is None else mask
 pos=sub&(a['n']>0);both=pos&(a['nw']>0);m=metrics(a,x);r=metrics(a,base)
 rec={'name':name,'reference':refname,'scope':scope,'queries':sub.sum(),'positive_queries':pos.sum(),'mixed_queries':both.sum(),'groups':np.unique(a['groups'][sub]).size,'changed':np.count_nonzero((x!=base).any(1)&sub)}
 for k,v in m.items():
  ix=pos if k in ('map10','hit1','recall10')else both if k=='choice'else sub
  total=k in ('active','weak','weak1','sparse')
  rec[k]=v[ix].sum() if total else v[ix].mean()if ix.any()else None
  d,lo,hi=ci((v-r[k])[ix],a['groups'][ix],total)
  rec[k+'_delta']=d;rec[k+'_low']=lo;rec[k+'_high']=hi
 for key,sgn in [('active',1),('weak',-1)]:
  overlap=(x[:,:,None]==base[:,None,:])
  plus=((labels(a,x)==sgn)&~overlap.any(2))[sub].sum()
  minus=((labels(a,base)==sgn)&~overlap.any(1))[sub].sum()
  rec[key+'_added']=plus;rec[key+'_lost']=minus
  assert abs(float(rec[key+'_delta'])-(plus-minus))<1.e-6
 rec['first_gained']=np.count_nonzero((m['active']>0)&(r['active']==0)&sub)
 rec['last_lost']=np.count_nonzero((m['active']==0)&(r['active']>0)&sub)
 return rec
def pooled_later(p,x):
 assert x.shape==(N,10)
 return np.vstack([x,p['orig'][N:]])
def sparse_slate(a,h,ids):
 """Eligible (query,target) union keyed by stable, deterministic integer coordinates."""
 assert np.array_equal(h['group'],a['groups'])
 validate(ids,a['ok'],pad=True)
 q=h['q'].astype('i8');t=h['t'];assert t.min()>=0 and t.max()<TGT and q.min()>=0 and q.max()<N
 hist=q*TGT+t;assert np.unique(hist).size==len(hist)
 slots=(np.arange(N,dtype='i8')[:,None]*TGT+ids)[ids>=0]
 hist=hist[a['ok'][t]];ix=np.flatnonzero(a['ok'][t])
 union=np.union1d(slots,hist)
 sl=np.full(len(union),-1,'i2');hi=np.full(len(union),-1,'i4')
 sl[np.searchsorted(union,slots)]=np.nonzero(ids>=0)[1]
 hi[np.searchsorted(union,hist)]=ix
 q,t=np.divmod(union,TGT)
 assert np.all((sl>=0)|(hi>=0))
 return dict(q=q.astype('i4'),t=t.astype('i2'),slot=sl,hist=hi)
