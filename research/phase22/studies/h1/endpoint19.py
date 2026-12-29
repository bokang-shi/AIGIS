"""Recover all previously frozen Phase XV endpoints, with exactly ten distinct predictions."""
import hashlib,os,sys,csv,json
from pathlib import Path
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent
X=Path(os.environ['XIX'])
O=X/'results/competition/endpoints'
B=H.parents[1]/'benchmark_2026-12-23/retrieved/reports/endpoint_scores.tsv'
I=X.parent/'phase13_2026-12-18/competition/outputs/ppb36';A=I/'analysis'
V=X.parent/'phase15_2026-12-19/fusion/locked'
T=2637
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def handle(p,keys,m):
 m[str(p.relative_to(X.parent)).replace(chr(92),'/')]=sha(p)
 with np.load(p,allow_pickle=False)as z:return tuple(z[k]for k in keys)
def table(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def load():
 m={}
 def read(p,*k):return handle(p,k,m)
 def tsv(p):
  m[p.relative_to(X.parent).as_posix()]=sha(p)
  return pd.read_table(p)
 assert sha(V/'predictions.json')=='0d2871ef71b0b334b629741ec09cbd8f3781612521b89a6b1bf03f0fbfb13407'
 receipt=json.loads((V/'predictions.json').read_text())
 assert sha(V/'lock.json')==receipt['lock']
 incl,=read(X.parent/'phase14_2026-12-19/fusion/eligible_external.npz','include')
 ids=np.flatnonzero(incl);assert len(ids)==107869
 ax=tsv(I/'axes.tsv');reg=tsv(A/'common/registry.tsv')
 assert (ax.target==reg.target).all()and np.array_equal(ax.both,reg.shared)and ax.both.sum()==2117
 ok=ax.both.to_numpy(bool)
 q,t,vocab=read(A/'truth.npz','q','t','vocab')
 lookup=pd.Index([int(a[6:])for a in ax.target]).get_indexer(vocab);idx=lookup[t]
 keep=(idx>=0)&incl[q]&ok[idx]
 actid=np.searchsorted(ids,q[keep]);act=actid*T+idx[keep]
 assert len(act)==109324 and len(np.unique(actid))==80526
 sc,parent=read(A/'input.npz','sc','parent')
 g=sc[incl].astype('S36');empty=g==b'';g[empty]=np.char.add(b'A_',parent[incl][empty])
 assert not (g==b'A_').any()
 scaffold=np.unique(g,return_inverse=True)[1].ravel()
 orders={}
 for name in ('ppb3_mean','ppb3_max','ppb4_max'):
  h,=read(A/'lists'/('shared_'+name+'.npz'),'rank');ix=h[incl,:10];assert ix.min()>=0
  orders[name]=lookup[ix].astype('i2')
 a,b=read(A/'common/lists/shared_conplex.npz','q','top')
 np.testing.assert_array_equal(np.sort(a),np.unique(q[keep]))
 c=np.full((len(ids),10),-1,'i2');c[np.searchsorted(ids,a)]=b[:,:10]
 orders['conplex']=c
 for method,h in receipt['files'].items():
  p=V/(method+'.npz');assert sha(p)==h
  y,=read(p,'order');orders[method]=y
 for k,u in orders.items():
  if k=='conplex':u=u[u[:,0]>=0]
  assert u.shape[1]==10 and u.min()>=0 and u.max()<T and ok[u].all(),k
  assert (np.diff(np.sort(u,axis=1),axis=1)>0).all(),k
 raw=tsv(A/'assays/public.tsv.gz')
 df=raw[raw.q.isin(ids)&ok[raw.t.to_numpy()]&(raw.kind=='B')&(raw.endpoint!='EC50')].copy()
 df['q']=np.searchsorted(ids,df.q)
 fields=['q','doc','kind','endpoint']
 stable=df.groupby(['q','t']).y.transform('nunique')==1
 df=df[stable&(df.doc>=0)].drop_duplicates(fields+['t']).sort_values(fields+['t']).copy()
 df['pid']=df.groupby(fields,sort=False).ngroup()
 df['mixed']=df.groupby('pid').y.transform('nunique')==2
 assert set(df.y.unique())=={0,1}
 return orders,df,scaffold,act,m
def bygroup(v,g):
 _,id=np.unique(g,return_inverse=True);id=id.ravel();n=id.max()+1
 if n<2:return (float('nan'),)*3
 d=np.bincount(id,weights=v-v.mean())/len(v)
 sd=np.sqrt((d@d)*n/(n-1.))
 leave=(v.sum()-np.bincount(id,weights=v))/(len(v)-np.bincount(id))
 return sd,leave.min(),leave.max()
def units(df,ranks):
 for e,z in [('all',df)]+list(df.groupby('endpoint')):
  for name,label in [('active_found',1),('weak_returned',0),('preference',None)]:
   if label is not None:
    units=z[z.y==label];n=len(units)
    if n==0:continue
    ix=units.index.to_numpy();values={k:(np.asarray(s)[ix]>0).astype(float)for k,s in ranks.items()if (s[ix]>=0).all()}
   else:
    mixed=z[z.mixed];cols=['pid','doc','q']
    if mixed.empty:continue
    u=mixed[mixed.y==1].merge(mixed[mixed.y==0],on=cols,suffixes=('_a','_b'))
    units=u.drop_duplicates('pid').set_index('pid').sort_index()
    idx=np.searchsorted(units.index.to_numpy(),u.pid);cnt=np.bincount(idx);values={};n=len(u)
    for k,s in ranks.items():
     if np.any(s[mixed.index.to_numpy()]<0):continue
     votes=.5+.5*np.sign(s[u.ix_a.to_numpy()].astype('f')-s[u.ix_b.to_numpy()].astype('f'))
     values[k]=np.bincount(idx,weights=votes)/cnt
   yield e,name,units,n,values
def recover(orders,df,sc,truth):
 df=df.reset_index(drop=True);df['ix']=df.index
 ranks={};rows=[];changes=[];overall=[]
 for k,u in orders.items():
  x=u[df.q.to_numpy()];hit=x==df.t.to_numpy()[:,None]
  ranks[k]=np.where(x[:,0]<0,-1,hit.any(1)*(10-hit.argmax(1)))
  n=np.bincount(truth//T,minlength=len(u));sel=n>0
  h=np.isin(np.arange(len(u))[:,None]*T+u,truth)&(u>=0)
  p=h.cumsum(1)/np.arange(1,11)
  overall.append(dict(method=k,eligible=int(sel.sum()),denominator=int(n.sum()),active=int(h.sum()),map10=((h*p).sum(1)[sel]/n[sel]).mean(),
     hit1=h[sel,0].mean(),recall=(h.sum(1)[sel]/n[sel]).mean()))
 for e,name,z,total,v in units(df,ranks):
  for k,s in v.items():
   info=dict(endpoint=e,metric=name,method=k,units=len(z),observations=total,queries=z.q.nunique(),documents=z.doc.nunique(),scaffolds=len(np.unique(sc[z.q.to_numpy()])))
   docs=z.doc.to_numpy()
   rows.append(dict(**info,score=s.mean(),total=s.sum(),doc_average=pd.Series(s).groupby(docs).mean().mean()))
   if k not in ('measured','leader','risk9','risk14','balanced','flagship','external','prior_dp'):continue
   for other in ('ppb3_mean','ppb3_max','ppb4_max','conplex','measured','leader'):
    if other not in v or other==k:continue
    x=s-v[other]
    a,lo,hi=bygroup(x,docs);b,_,_=bygroup(x,sc[z.q.to_numpy()])
    delta=x.mean();width=1.96*max([q for q in (a,b)if np.isfinite(q)],default=np.nan)
    changes.append(dict(**info,other=other,difference=delta,lower=delta-width,upper=delta+width,
      left_doc_min=lo,left_doc_max=hi,doc_se=a,scaffold_se=b,up=int((x>0).sum()),down=int((x<0).sum())))
 return rows,overall,changes
def verify(rows):
 assert sha(B)=='28c2553064c2f9abd86e72e956908a80e58bc7eb7911c84487d2a99638512f9e'
 old=[r for r in csv.DictReader(B.open(),delimiter='\t')if r['panel']=='public'and r['scope']=='binding'and r['kind']=='all']
 def key(r):return tuple(r[k]for k in ['endpoint','metric','method'])
 t={key(r):r for r in rows}
 for r in old:
  h=t[key(r)]
  assert all(h[k]==int(r[k])for k in ['units','observations','queries','documents']),key(r)
  assert abs(float(r['score'])-h['score'])<1.e-10 and abs(float(r['doc_average'])-h['doc_average'])<1.e-10,(key(r),r['score'],h)
 return len(old)
def main():
 orders,data,sc,truth,m=load()
 rows,overall,changes=recover(orders,data,sc,truth)
 count=verify(rows);print('historical checks',count,len(rows),'rows',len(overall),'methods',flush=True)
 for k,a in [('by_endpoint',rows),('overall',overall),('changes',changes)]:table(O/(k+'.tsv'),a)
 files={p.name:sha(p)for p in O.glob('*.tsv')}
 (O/'verified.json').write_text(json.dumps(dict(data=m,lock=sha(V/'lock.json'),predictions=sha(V/'predictions.json'),
     checks=count,reference=sha(B),files=files,code=sha(Path(__file__))),indent=1)+'\n')
 for e in ('all','IC50','Kd'):
  for k in ('leader','measured','risk9','risk14'):
   print(e,k,' '.join(str(round(r['score'],5))for r in rows if r['endpoint']==e and r['method']==k))
if __name__=='__main__':main()
