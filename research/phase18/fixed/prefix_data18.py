"""Nested inputs for rank-conditional, normalized AP gains.

Only native features, historical predictions and the three available training
folds are consulted. Reading the held incumbent is reserved for a separate
scorer. Original measured-active counts include positives outside the list.
"""
from prefix_wire18 import *
import prefix_wire18 as old
from scipy.sparse import load_npz
from scipy.special import softmax
import psutil
PREF=B/'prefix';PREF.mkdir(exist_ok=True)
VERSION='prefix-1'
ARCHIVE=('omission','chemistry','placebo','ordinary','identity','atlas_multi','atlas_single','atlas_regroup','atlas_flipsign',
         'context_paper','context_dense','context_pseudopaper','context_shufflesign')
ACTIVE=('omission','chemistry','ordinary','identity','atlas_multi','atlas_single','context_paper','context_dense')
def inputs():
 assert sha(ROSTER)==EPDECL and sha(DESIGN)==DECLARATION
 r=json.loads(DESIGN.read_text());assert r['reported_outcomes_used']==0
 assert sha(PANEL)==r['files'][PANEL.name]
 x=read(PANEL)
 for k,v in x.items():assert digest(v)==r['fields'][k]
 assert x['safe'].sum()==18323
 u=source();np.testing.assert_array_equal(u['eligible'],x['eligible'])
 proof={};approved={}
 for key in ARCHIVE:
  prefix,root,arm=('atlas',B/'atlas',key[6:])if key.startswith('atlas_')else(
      ('neighborhood',B/'neighborhood',key[8:])if key.startswith('context_')else('completion',SPACE,key))
  card=REPORT/(prefix+'_fit_'+arm+'.json');r=json.loads(card.read_text());c=r['configuration']
  assert c['arm']==arm and c['registry']==EPDECL and c['slates']==DECLARATION
  assert c['role']==MARK and c['teacher']==sha(PROXY) and c['inner']==[CUT,MORE]
  if prefix=='completion':assert r['uses_development_outcomes']==0
  else:assert c['development_outcomes']==0
  assert r['hash']==stamp(c)and c['epochs']==len(r['history'])==14
  for k,v in c['source'].items():assert sha(HERE/(k+'.py'))==v
  packet=root/(arm+'_rank.npz');model=root/(arm+'.pt')
  for f in (model,packet):assert sha(f)==r['files'][f.name]
  proof[key]=sha(card);approved[key]=(r,packet,sha(card))
 return u,x,approved,proof
def host(check,limit=2.82):
 gc.collect();now=psutil.Process().memory_info().rss/2**30;free=psutil.virtual_memory().available/2**30
 if now>limit or free<2.16:raise MemoryError((check,now,free))
 return round(now,3)
def recovery(k,x):
 roster=dict(fold=x['fold'],safe=x['safe'],eligible=read(checkfile(RAW),'eligible')['eligible'])
 assert np.array_equal(np.flatnonzero(roster['eligible']),x['eligible'])
 pin=json.loads(DESIGN.read_text())
 q=np.flatnonzero(x['safe'])
 key='slate'+str(k)
 ids=x['eligible'][x[key][q,:CUT]]
 assert (x[key][q,:CUT]>=0).all()and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
 values=np.empty((len(q),CUT,len(old.ANCHORS)),'f')
 visited=np.zeros(len(q),'i1');sources=[]
 for g in range(4):
  sub,candidates,columns,note=old.recover(roster,k,g)
  pos=np.searchsorted(q,sub)
  np.testing.assert_array_equal(q[pos],sub);assert np.all(x['fold'][sub]==g)
  assert note['group']==old.route(k,g) and note['receiver']==g
  match=(ids[pos,:,None]==candidates[:,None,:])
  assert np.all(match.sum(2)==1)
  where=match.argmax(2)
  for j,field in enumerate(old.ANCHORS):values[pos,:,j]=take(columns[field],where)
  visited[pos]+=1;sources.append(note)
  del columns,candidates,match;gc.collect()
 assert sources==pin['panels'][str(k)]
 assert (visited==1).all()and np.isfinite(values).all()
 return q,ids,values,sources

def connections(u):
 from scipy.sparse import csr_matrix
 f=u['eligible'];columns=[];names=[]
 for name in ('seq','esm','family','mf','physical'):
  z=read(checkfile(BIOLOGICAL),name)[name]
  v=z[f[:,None],f]
  np.fill_diagonal(v,0.)
  v=np.maximum(v,0.)
  v=v/v.max(1,keepdims=True).clip(1.e-6)
  columns.append(v.astype('f'));names.append(name);del z
 # The bank is historical only, independent of all development folds.
 a=u['i'];t=u['t'].astype('i4');s=u['y']
 c=np.bincount(a);norm=(1./np.sqrt(c[a])).astype('f')
 def observed(mask):
  return csr_matrix((norm[mask],(a[mask],t[mask])),shape=(len(c),T))
 recorded=observed(s!=0);active=observed(s>0);weak=observed(s<0)
 for name,prop in [('assayed',recorded.T@recorded),('positive',active.T@active),('opposed',active.T@weak+weak.T@active)]:
  values=prop.toarray().astype('f');np.fill_diagonal(values,0.)
  values=np.log1p(values);values/=values.max(1,keepdims=True).clip(1.e-6)
  columns.append(values);names.append(name)
 matrix=np.stack(columns,axis=2)
 assert np.isfinite(matrix).all()
 return matrix,names
def rotation(q,ids):
 # Rotate the historical messages within rank bands, using a fixed key
 # for each molecule. Duplicates and reordered queries get identical keys.
 fp=read(checkfile(RAW),'packed')['packed'][q]
 scalar=np.fromiter((int.from_bytes(hashlib.sha256(row.tobytes()).digest()[:4],'little')for row in fp),dtype='u4')
 bands=np.arange(CUT)[None,:]//3
 shift=1+((scalar[:,None]>>bands)&1)
 j=np.arange(CUT)
 value=(3*bands+(j+shift)%3).astype('i4')
 assert (value!=j).all()and (np.sort(value,axis=1)==j).all()
 return value
def prepare(k,x,records):
 q,ids,base,panels=recovery(k,x);groups=x['groups'][q]
 tr=x['fold'][q]!=k;te=~tr
 assert not np.intersect1d(groups[tr],groups[te]).size
 names=list(old.ANCHORS);width=len(names)
 extras=4+2+4*len(ARCHIVE)
 values=np.empty((len(q),CUT,width+extras),'f')
 values[:,:,:width]=base;del base
 for j in range(3):
  values[:,:,width+j]=x['margin'+str(k)][q,j,None]
  names.append('native_gap_'+str(j))
 values[:,:,width+3]=np.log1p(np.arange(CUT))[None,:];names.append('log_position')
 contrast=paired()
 for j,name in enumerate(('report','conditional')):
  values[:,:,width+4+j]=contrast[name][q[:,None],ids]
  names.append('historical_molecule_'+name)
 start=len(names);del contrast;gc.collect()
 for index,arm in enumerate(ARCHIVE):
  columns=series(records[arm],k,x)[1][:,:CUT]
  for j,label in enumerate(('posterior','active','observed','sign')):
   values[:,:,len(names)]=columns[:,:,j]
   names.append(arm+'_'+label)
 assert len(names)==values.shape[2]and np.isfinite(values).all()
 # All intensities are normalized with the upstream training fold only.
 numeric=values[tr];mu=numeric.mean((0,1),dtype='f8').astype('f');sd=numeric.std((0,1),dtype='f8').astype('f').clip(.01)
 del numeric
 np.subtract(values,mu,out=values);np.divide(values,sd,out=values);np.clip(values,-7.,7.,out=values)
 assert np.isfinite(values).all()
 positions=x['slate'+str(k)][q,:CUT].astype('i4')
 np.testing.assert_array_equal(x['eligible'][positions],ids)
 # Labels enter only after features and masking have been reconstructed.
 allsigns=training(k,x);truth=allsigns[q[:,None],ids];count=(allsigns[q]>0).sum(1).astype('i4')
 assert not count[te].any() and not truth[te].any()
 assert np.all((truth>0).sum(1)<=count)
 assert np.all(count[tr][(truth[tr]>0).any(1)]>0)
 del allsigns
 idx=rotation(q,ids);test=np.asarray([3,1,3,7,15])
 np.testing.assert_array_equal(idx[test],rotation(q[test],ids[test]))
 cross=dict(raw=digest(values),q=digest(q),ids=digest(ids),targets=digest(positions),y=digest(truth),n=digest(count),
    mean=digest(mu),sd=digest(sd),rotation=digest(idx),k=k,columns=names,historical_start=start,
    pages=panels,train=int(tr.sum()),held=int(te.sum()),tr=digest(tr),groups=digest(groups),held_labels=0)
 return dict(q=q,ids=ids,x=values,y=truth,total=count,target=positions,shuffle=idx,train=tr,mean=mu,sd=sd),cross
if __name__=='__main__':
 u,x,models,pins=inputs()
 log('history',len(pins),list(models))
 m,links=connections(u);log('links',m.shape,links,host('links'));del m
 data,stamp0=prepare(0,x,models)
 log('fold exposure',data['x'].shape,stamp0['train'],stamp0['held'],host('fixture'))

