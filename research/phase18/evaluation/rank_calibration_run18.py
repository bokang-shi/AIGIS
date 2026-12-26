"""Two CPU tasks. Seal independent predictions before evaluating measured rows."""
from rank_calibration_fit18 import *
import rank_calibration18 as api
import csv,gc
KEEP=('cross_calibrated','cross_lean','cross_sign','both_pooled','both_retained','reduce_guard')
BATCH=576
def calibration(x,reference,bins):
 y=np.full_like(x,np.nan,dtype='f');good=np.isfinite(x).all(1)
 assert len(bins)==len(reference) and np.isfinite(reference).all()
 for j,col in enumerate(reference.T):
  vals,first,cnt=np.unique(col,return_index=True,return_counts=True)
  mid=.5*(bins[first]+bins[first+cnt-1])
  q=np.interp(x[good,j],vals,mid).clip(.00002,.99998)
  y[good,j]=np.log(q)-np.log1p(-q)
 return y
def wide(inputs):
 name=inputs.panel
 g=inputs.book
 args=inputs.raw('wide/'+name+'/index.npz')
 for k,h in [('origin','origin'),('axis','axis'),('source','source'),('fold','fold'),('supported','known')]:
  np.testing.assert_array_equal(args[k],g[h])
 ids=args['ids']
 assert ids.shape==(inputs.n,184) and not g['known'][ids[ids>=0]].any()
 assert stamp(args['original'].astype('i4'))==inputs.source['refs']['plain']
 return ids
def fold_scores(inputs,ids,fold,interpolation):
 name=inputs.panel
 ix=np.flatnonzero(inputs.fold==fold)
 valid=ids[ix]>=0
 def load_score(path):
  data=inputs.raw(path)
  np.testing.assert_array_equal(data['index'],ix)
  a=data['scores']
  assert a.shape==(*valid.shape,4)and np.array_equal(np.isfinite(a).all(2),valid)
  assert data['heads'].tolist()==['report','sign','active','list']
  assert str(data['source'])==inputs.source['source']and str(data['proof'])==inputs.source['proof']and int(data['fold'])==fold
  return data
 if interpolation:
  arms=('rich','unoriented','balanced','portable')
  return ix,{tag:load_score(f'widefit/{name}/{tag}/{fold}/{name}.npz')['scores']for tag in arms}
 block=inputs.book['family'][ids[ix]]
 raw=np.full((*valid.shape,4),np.nan,'f')
 normalized=raw.copy()
 ref=None
 for j in range(4):
  ds=load_score(f'widecross/{name}/{fold}/{j}.npz')
  assert int(ds['block'])==j and not np.intersect1d(ix,ds['anchor']).size
  if ref is None:ref=ds['anchor']
  else:np.testing.assert_array_equal(ds['anchor'],ref)
  m=valid&(block==j)
  raw[m]=ds['scores'][m]
  normalized[m]=calibration(raw[m],ds['reference'],ds['bins'])
 assert np.array_equal(np.isfinite(normalized).all(2),valid)
 return ix,(raw,normalized)
def prefixes(z,j):
 return {k:z[k][j]for k in ('prior','narrow','depth','large')}
def batches(inputs,direct,ids,interp=False):
 out={};registered=np.zeros(inputs.n,bool)
 if interp:other=inputs.read('exposed')
 for fold in range(5):
  ix,models=fold_scores(inputs,ids,fold,interp)
  print('loaded','chemistry'if interp else'crossed',fold,len(ix),flush=True)
  def select(b):
   j=ix[b]
   p=prefixes(inputs.book,j)
   args=inputs.known,p,direct[0][j],direct[1][j],ids[j]
   if interp:
    return api.interpolation(*args,{k:a[b]for k,a in models.items()},other['corrected'][j],other['quality'][j].astype('f'))
   return api.crossed(*args,models[0][b],models[1][b])
  for lo in range(0,len(ix),BATCH):
   sl=slice(lo,lo+BATCH);j=ix[sl]
   assert not registered[j].any();registered[j]=True
   result=select(sl)
   if not out:out={k:np.empty((inputs.n,10),'i2')for k in result}
   assert set(out)==set(result)
   for k,w in result.items():
    assert w.shape==(len(j),10)and w.min()>=0 and w.max()<20429
    assert (np.diff(np.sort(w,axis=1),axis=1)>0).all()
    out[k][j]=w
  test=np.r_[0,0,len(ix)-1,np.random.default_rng(18291).permutation(len(ix))[:94]]
  for k,v in select(test).items():np.testing.assert_array_equal(v,out[k][ix[test]])
  del models;gc.collect()
 assert registered.all()
 if interp:
  same=stamp(out['baseline'].astype('i4'))==inputs.source['refs']['rich']
  print('float baseline parity',same,flush=True)
  # The upstream fit used the same raw log probabilities. Different
  # vector libraries can vary at exact near-ties. Audit this separately.
 return out
def frozen(inputs,phase,orders,cards):
 path=inputs.out/(phase+'.npz')
 receipts=dict(source=ASSET,code=signed(Path(__file__)),fit=signed(Path(__file__).with_name('rank_calibration_fit18.py')),
     inference=signed(Path(api.__file__)),panel=inputs.panel,query=inputs.source['source'],phase=phase,
     cards=cards,orders={k:stamp(v.astype('i4'))for k,v in orders.items()},data=emit(path,orders))
 store(path.with_suffix('.json'),receipts)
 return signed(path.with_suffix('.json'))
def metrics(inputs,forecasts):
 data=inputs.read('evaluation')
 q,t,y=map(data.get,('q','t','y'));n=inputs.n
 active=y==1
 known=inputs.known[t]
 assert np.isin(y,[0,1]).all()and len(np.unique(q.astype('i8')*20429+t))==len(q)
 rows=[]
 for k,v in forecasts.items():
  match=v[q]==t[:,None]
  seen=match.any(1)
  row=dict(method=k,hash=stamp(v.astype('i4')),direct=int(inputs.known[v].sum()))
  for key,mask in [('all',np.ones(len(q),bool)),('held',~known),('supported',known)]:
   pos=mask&active
   count=np.bincount(q[pos],minlength=n)
   eligible=count>0
   hit=pos&seen
   r=np.zeros((n,10),'u1');r[q[hit],match[hit].argmax(1)]=1
   ap=(r*r.cumsum(1)/np.arange(1.,11.)).sum(1)
   for label,val in dict(map=float(np.mean(ap[eligible]/count[eligible])),first=int(r[:,0].sum()),A=int(hit.sum()),
       W=int((seen&mask&~active).sum()),targets=len(np.unique(t[hit])),queries=int(eligible.sum())).items():
    row[key+'_'+label]=val
  rows.append(row)
 return rows
def run(name,threads):
 start=time.monotonic()
 inputs=Inputs(name)
 direct=direct_fit(inputs,threads)
 gc.collect()
 ids=wide(inputs)
 blocked=batches(inputs,direct,ids)
 left=frozen(inputs,'crossed',blocked,direct[-1])
 chem=batches(inputs,direct,ids,True)
 right=frozen(inputs,'chemistry',chem,direct[-1])
 keep={k:v for k,v in {**blocked,**chem}.items()if k in KEEP}
 assert set(keep)==set(KEEP)
 reduced=emit(inputs.out/'selected.npz',keep)
 scores=metrics(inputs,{**blocked,**chem})
 path=inputs.out/'metrics.tsv'
 with path.open('w',encoding='utf8',newline='')as f:
  writer=csv.DictWriter(f,fieldnames=list(scores[0]),delimiter='\t',lineterminator='\n')
  writer.writeheader();writer.writerows(scores)
 journal=inputs.out/'receipt.json'
 details=dict(source=ASSET,panel=name,crossed=left,chemistry=right,staged=reduced,results=signed(path),variants=len(scores),
   parity=stamp(chem['baseline'].astype('i4'))==inputs.source['refs']['rich'],models=direct[-1],
   code={k:signed(HERE/k)for k in ('rank_calibration18.py','rank_calibration_fit18.py','rank_calibration_run18.py')})
 if journal.exists():assert all(text(journal)[k]==v for k,v in details.items())
 else:store(journal,dict(details,seconds=time.monotonic()-start,job=os.environ['PBS_JOBID']))
 for s in sorted(scores,key=lambda p:-p['all_map']):
  print(s['method'],round(s['all_map'],6),s['held_A'],s['held_W'],s['supported_A'],s['supported_W'],flush=True)
 print('complete',signed(journal),flush=True)
def smoke(name):
 reader=Inputs(name,True);sl=slice(0,71);n=71
 rng=np.random.default_rng(123)
 known=reader.known;d=np.flatnonzero(known);t=np.flatnonzero(~known)
 p=prefixes(reader.book,sl);ids=np.stack([rng.choice(t,184,replace=False)for _ in range(n)])
 di=np.stack([rng.choice(d,36,replace=False)for _ in range(n)])
 ds=rng.normal(size=(n,36,3)).astype('f')
 raw=rng.normal(size=(n,184,4)).astype('f')
 norm=calibration(raw.reshape(-1,4),np.quantile(raw.reshape(-1,4),np.linspace(0,1,50),axis=0),np.linspace(0,1,50)).reshape(raw.shape)
 args=known,p,di,ds,ids
 a=api.crossed(*args,raw,norm)
 z=reader.read('exposed')
 b=api.interpolation(*args,{k:raw for k in ('rich','balanced','unoriented','portable')},z['corrected'][sl],z['quality'][sl])
 assert set(KEEP)<=set(a)|set(b)
 for key,v in {**a,**b}.items():assert v.shape==(n,10)and (np.diff(np.sort(v,axis=1),axis=1)>0).all()
 print('API checks',name,len(a),len(b))
 results=metrics(reader,dict(baseline=reader.book['prior']))
 print('Scoring check',results)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run checks')
 parser=argparse.ArgumentParser()
 parser.add_argument('--probe',action='store_true')
 parser.add_argument('--slot',type=int,choices=(1,2))
 parser.add_argument('--threads',type=int,default=4)
 a=parser.parse_args()
 if a.probe:
  for nm in NAMES:smoke(nm)
 else:run(NAMES[a.slot-1],a.threads)
