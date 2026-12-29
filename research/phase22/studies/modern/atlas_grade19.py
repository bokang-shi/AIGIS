"""Grade the signed release only on the common rows and columns fixed before outcome linkage."""
from pathlib import Path
import json,hashlib,os,io,csv,gzip
import numpy as np
K=(1,3,5,10,20,50)
PANEL='8e79e97004b0323f30645e0b4fad2871ae2e93af9de7ca5b24cab149276cf647'
CODE='e77479d41a36c9f8c448debe7732897f5c7b5f766ea8419941b471804e211f3c'
JOIN='9b152c66ef093e7ce2b5bc6f4b97a54dcafbad7adc4bd0fd27c68e6ac1d0b232'
PLANS='245923db9179d31a36856c7b6dfc140008efce0aa0d8d403c0d57f70f052a620'
def sha(f):
 with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def put(f,text):
 temp=f.with_suffix('.writing');temp.write_text(text,newline='\n');temp.replace(f)
def decode(r):
 y=np.zeros((r['rows'],r['columns']),'u1')
 for i,l in enumerate(r['codes']):
  if not l:continue
  a=np.cumsum(l);y[i,a//8]=a%8
 return y
def one(v,x):
 # ROC probability of strict win plus half a tie. AP evaluated at distinct thresholds.
 a=v.sum();b=len(v)-a
 if not a or not b:return [np.nan]*3
 ix=np.argsort(-x,kind='stable')
 mask=np.r_[np.diff(x[ix])!=0,True]
 k=np.flatnonzero(mask)+1;tp=np.cumsum(v[ix])[mask];fp=k-tp
 dp=np.diff(tp,prepend=0);dn=np.diff(fp,prepend=0)
 return [np.sum(dp*(b-fp+.5*dn))/(a*b),np.sum(dp*tp/k)/a,float(v[ix[0]])]
def unit(x,y):
 assert x.shape==y.shape
 val=np.isfinite(x);x=np.where(val,x,-np.inf)
 order=np.argsort(-x,axis=1,kind='stable')[:,:max(K)]
 motif=np.take_along_axis(y,order,axis=1)*np.take_along_axis(val,order,axis=1)
 z=np.array([one((r[m]&2)>0,t[m])for r,t in zip(y,x)for m in [(r&6)>0]])
 return motif,z
def curve(model,bits,z,y):
 n=(y&1).sum(1);r=n>0;g=np.isfinite(z[:,0])
 assert np.array_equal(g,((y&2)>0).any(1)&((y&4)>0).any(1))
 for k in K:
  h=bits[:,:k]&1;a=h.sum(1)
  ap=np.sum(h*h.cumsum(1)/np.arange(1,k+1),axis=1)[r]
  yield dict(model=model,k=k,all=len(y),positive=int(r.sum()),targets=y.shape[1],labels=int(n.sum()),
   map=(ap/n[r]).mean(),capped=(ap/np.minimum(k,n[r])).mean(),recall=(a[r]/n[r]).mean(),
   hit=(a[r]>0).mean(),found=int(a.sum()),strong=int(((bits[:,:k]&2)>0).sum()),weak=int(((bits[:,:k]&4)>0).sum()),
   mixed=int(g.sum()),auc=z[g,0].mean(),ap=z[g,1].mean(),first=z[g,2].mean())
def table(rows):
 f=io.StringIO();w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
 w.writeheader()
 for r in rows:w.writerow({k:format(v,'.10g')if isinstance(v,(float,np.floating))else v for k,v in r.items()})
 return f.getvalue()
def compact(y,bits,z):
 return [[int(sum(1<<int(j)for j in np.nonzero(r&1)[0])),int(np.sum((r[:10]&2)>0)),int(np.sum((r[:10]&4)>0))]
         +([round(float(a),12)for a in z[i]]if np.isfinite(z[i,0])else []) for i,r in enumerate(bits)]
def grades(x,mean,sd,names):
 from scipy.stats import rankdata
 for mode in ('','z_'):
  z=x if not mode else (x-mean)/sd
  for i,name in enumerate(names):yield mode+name,z[:,:,i]
  indices=[names.index('avg_'+v)for v in ('kd','ki','ic50')]
  yield mode+'equal_rank',sum(rankdata(z[:,:,i],axis=1)for i in indices)/3
def run():
 root=Path(os.environ['RUN'])/'results/modern/atlas_v1'
 out=root/'evaluation'/os.environ['REL'];out.mkdir(parents=True,exist_ok=True)
 panel=Path(__file__).with_name('atlas_panel.json');assert sha(panel)==PANEL
 assert sha(root/'join.json')==JOIN and json.loads((root/'join.json').read_text())['plans']==PLANS
 meta=json.loads((root/'forecast.json').read_text())
 assert meta['join']==JOIN and meta['code']==CODE and sha(root/'forecast.npz')==meta['forecast']
 with np.load(root/'forecast.npz',allow_pickle=False)as a:d={k:a[k]for k in a}
 m=decode(json.loads(panel.read_text()))
 assert m.shape==(593,2611)and np.all((m&6)!=6)and np.sum((m&1).any(1))==458
 q=d['primary'];common=d['common'];t=d['ti'][common];y=m[q][:,t]
 assert len(q)==573 and len(t)>2500 and (np.diff(q)>0).all()and (np.diff(t)>0).all()
 addr={s:i for i,s in enumerate(d['di'])};i=np.array([addr[s]for s in d['primary_id']])
 assert len(set(i))==len(q)and np.array_equal(d['qi'][i],q)
 assert np.array_equal(common,(d['count'][i]>0).all(0))
 x=d['scores'][i][:,common];names=list(d['names'].astype(str))
 assert x.shape==(len(q),len(t),21) and np.isfinite(x).all()
 controls={};zs={};rows=[]
 for key,values in grades(x,d['mean'][common],d['sd'][common],names):
  bits,z=unit(values,y)
  controls[key]=bits;zs[key]=z
  rows.extend(curve(key,bits,z,y))
  if key in ('avg_kd','avg_ki','avg_ic50','equal_rank','z_avg_kd'):print(table([rows[-3]]).splitlines()[1])
 assert len(rows)==44*len(K)
 put(out/'summary.tsv',table(rows));put(out/'ten.tsv',table([r for r in rows if r['k']==10]))
 with (out/'unit.writing').open('wb')as stream:
  np.savez_compressed(stream,keys=np.asarray(list(zs)),signs=np.stack(list(zs.values())),top=np.stack(list(controls.values())),q=q,t=t,labels=y)
 (out/'unit.writing').replace(out/'unit.npz')
 missing=list(map(int,np.setdiff1d(np.arange(2611),t)))
 data=dict(q=q.tolist(),removed=missing,rows=compact(y,controls['avg_kd'],zs['avg_kd']),panel=PANEL,forecast=meta['forecast'])
 put(out/'primary.json',json.dumps(data,separators=(',',':'))+'\n')
 files={f.name:sha(f)for f in [out/a for a in ('summary.tsv','unit.npz','ten.tsv','primary.json')]}
 manifest=dict(code=sha(Path(__file__)),release=os.environ['REL'],job=os.environ['PBS_JOBID'],plan=PLANS,panel=PANEL,
   inputs=sha(root/'forecast.json'),forecast=meta['forecast'],join=JOIN,n_models=len(zs),public_sha=meta['public_sha'],
   removed=missing,duplicate_records=meta['duplicate_records'],files=files)
 put(out/'signed.json',json.dumps(manifest,sort_keys=True,indent=1)+'\n')
 print('SIGNED',sha(out/'signed.json'),len(gzip.compress((out/'primary.json').read_bytes())),flush=True)
if __name__=='__main__':run()
