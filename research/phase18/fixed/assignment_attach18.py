"""Project exposure and signed response estimates into fixed candidate slots.

Raw histories and all choices are frozen before a new process opens the
measured-pair coordinates. This process does not use incumbent scores or
development labels. It uses incumbent identity addresses only.
"""
from bench import *
from series_paths18 import digest,compressed
import assignment_fit18 as fit
from assignment_fit18 import p,a,c,m,DIR,MODEL,CACHE
from alias_projection18 import FILE,PINS
import subprocess
ROUTES=('random','near','paper','direct','blend','linear')
POLICY=('reported','active','conditional','specialized')
FIELDS=('tree','linear','sign_tree','sign_linear','log_counts','prior','lift','sign_logit','report','activity',
        'relative','ratio','rank_report','rank_activity','lead_diagnostic','posterior')
EXTRA=24;NATIVE=99;SIZE=NATIVE+EXTRA
TRACE=REPORT/'assignment_attach.json';SUPP=DIR/'supplement.npz';RAW=DIR/'raw.npz'
SIGNS=CACHE/'diagnostics.npy';MATRIX=CACHE/'roles.npy'
def initialize():
 assert sha(FILE)==PINS[FILE.name]
 z=read(FILE,'eligible','packed','reverse')
 validate(z['packed'],z['eligible'],pad=True)
 assert z['packed'].shape==(N,NATIVE)and z['reverse'].shape==(N,4,72)
 return z
def open_forecasts(x,cfg):
 reports=[];sources=[];seen=np.zeros(TGT,bool)
 assert sha(p.MOLECULES)==p.PINS[p.MOLECULES.name]
 query=digest(read(p.MOLECULES,'fp')['fp'])
 for j in range(c.PARTS):
  card=fit.receipt(j);obj=json.loads(card.read_text());pin=obj['configuration']
  assert a.signature(pin)==obj['signature']and pin['slot']==j and pin['tasks']==c.PARTS
  assert pin['source']==sha(HERE/'assignment_fit18.py')and pin['model']==sha(HERE/'assignment_model18.py')
  assert pin['labels']==0 and pin['scope']==p.ROLE and pin['cases']==sha(c.NOTE)
  assert pin['schema']==cfg['chemistry']and pin['samples']==cfg['gallery']and pin['queries']==query
  assert tuple(pin['roles'])==m.TASKS and tuple(pin['features'])==m.FEATURES
  for s in (fit.result(j),fit.index_file(j)):assert sha(s)==obj['files'][s.name]
  ids=np.flatnonzero(x['slots']==j)
  assert ids.tolist()==pin['targets']and not np.any(seen[ids])
  seen[ids]=True
  manifest=json.loads(fit.index_file(j).read_text());assert manifest['signature']==obj['signature']
  assert [r['target']for r in manifest['diagnostics']]==ids.tolist()
  for name,refs in manifest['records'].items():
   path=MODEL/'heads'/manifest['bank']
   assert sha(path/(name+'.zip'))==refs['archive']and sha(path/(name+'.json'))==refs['information']
  slab=np.load(fit.result(j),mmap_mode='r')
  assert slab.shape==(N,len(ids),len(m.FEATURES))and slab.dtype==np.float32
  reports.append(sha(card));sources.append((ids,slab))
 assert np.array_equal(seen,x['count']>0)
 return reports,sources
def summaries(x):
 y=x['sign'];t=x['target']
 counts=np.column_stack([np.bincount(t[y==s],minlength=TGT)for s in (1,0)]).astype('i4')
 weight=np.column_stack([np.bincount(t[y==s],weights=x['paper_weight'][y==s],minlength=TGT)for s in (1,0)])
 assert (x['count']>=counts.sum(1)).all()and not counts[~x['eligible']].sum()
 axis=np.flatnonzero(x['eligible']);address=np.full(TGT,-1,'i4');address[axis]=np.arange(len(axis))
 return dict(support=counts,weight=weight,reported=x['count'],balance=x['degree_controls'],axis=axis,address=address)
def block(data,references,index):
 n=len(data['axis']);k=m.FEATURES
 x=np.zeros((len(index),n,len(k)),'f')
 for ids,slab in references:x[:,data['address'][ids]]=slab[index]
 return x.reshape(len(index),n,len(m.TASKS),2)
def inverse(y):
 order=np.argsort(-y,axis=1,kind='stable')
 rank=np.empty_like(order);np.put_along_axis(rank,order,np.arange(order.shape[1])[None,:],axis=1)
 return rank
def scores(data,raw,arm):
 axis=data['axis'];n=data['reported'][axis];matched=data['balance'][axis]
 active,weak=data['support'][axis].T
 series,negative=data['weight'][axis].T
 nrows=raw.shape[0]
 def channel(k):return raw[:,:,k,0].astype('d'),raw[:,:,k,1].astype('d')
 tree,linear=channel(0);st,sl=channel(4)
 total=n
 if arm=='near':tree,linear=channel(1)
 if arm=='paper':
  tree,linear=channel(2);st,sl=channel(5)
 if arm=='direct':
  tree,linear=channel(3);total=active
 if arm=='blend':
  tree=.54*tree+.16*channel(1)[0]+.30*channel(2)[0]
  linear=.54*linear+.16*channel(1)[1]+.30*channel(2)[1]
  st=.54*st+.46*channel(5)[0];sl=.54*sl+.46*channel(5)[1]
 if arm=='linear':
  tree=np.zeros_like(tree);st=np.zeros_like(st)
 direct=arm=='direct'
 prior=np.log((active+3.)/(weak+3.))
 if arm=='paper':prior=np.log((series+1.5)/(negative+1.5))
 # The strength of the historical count prior is explicit. The individual
 # logits are kept available for held-group calibration in a separate job.
 conf=(matched/(matched+10.))*(total/(total+12.))**.45
 scale=np.sqrt((active+weak)/(active+weak+12.))
 b=.23 if arm!='linear'else .80
 lift=conf*(tree+b*5.*np.tanh(linear/5.))
 response=prior+scale*(st+b*3.*np.tanh(sl/3.))
 logmass=np.log(total+1.)
 seen=lift+.53*logmass
 signed=seen+(.25 if direct else 1.)*log_expit(response)
 rel=lift+(.15 if direct else 1.)*(log_expit(response)-log_expit(prior))
 selective=rel+.22*logmass+(.10 if direct else .67)*log_expit(response)
 mask=(n>0)&(total>0)
 choices=np.stack([seen,signed,response+lift*.58,selective],axis=1)
 choices[:,:,~mask]=-1.e5
 top=np.argsort(-choices,axis=2,kind='stable')[:,:,:EXTRA]
 assert mask[top].all()
 level=np.log1p(inverse(choices[:,0]));rate=np.log1p(inverse(choices[:,1]))
 val=np.stack([np.broadcast_to(h,(nrows,len(n)))for h in (
    tree,linear,st,sl,logmass,prior,lift,response,seen,signed,rel,selective,
    level,rate,signed-choices[:,1].max(1,keepdims=True),expit(response))],axis=-1)
 val[:,~mask]=0.
 assert np.isfinite(val).all()
 return axis[top].astype('i2'),val.astype('f')
def proposals(order):
 # Admission roster shared by all model arms. Include both pure report
 # preferences and sign-aware nomination. No historical labels used here.
 pool=order[:,:,[0,1,3],:]
 key=(TGT*np.arange(len(pool),dtype='i8')[:,None,None,None]+pool).ravel()
 w=np.broadcast_to(3./(3.+np.arange(pool.shape[-1])),pool.shape)
 votes=np.bincount(key,weights=w.ravel(),minlength=len(pool)*TGT).reshape(len(pool),TGT)
 top=np.argsort(-np.round(votes,9),axis=1,kind='stable')[:,:EXTRA]
 assert np.all(take(votes,top)>0)
 return top.astype('i2')
def evaluate(data,raw,packed):
 orders=[];values=[]
 for arm in ROUTES:
  top,val=scores(data,raw,arm);orders.append(top);values.append(val)
 arr=np.stack(orders,axis=1)
 extra=proposals(arr);ids=np.column_stack((packed,extra))
 addr=data['address'][ids];assert (addr[ids>=0]>=0).all()
 selected=[];signs=[]
 for x in values:
  out=x[np.arange(len(ids))[:,None],addr];out[ids<0]=0.
  selected.append(out);signs.append(x[:,:,[6,7,9,11]])
 return arr,extra,np.stack(selected,axis=2).astype('f2'),np.stack(signs,axis=2).astype('f2')
def attach():
 assert ON_CX3
 started=time.time();z=initialize()
 x,cfg=c.verified();data=summaries(x);pins,workers=open_forecasts(x,cfg)
 np.testing.assert_array_equal(z['eligible'],x['eligible'])
 shape=(N,SIZE,len(ROUTES),len(FIELDS))
 tmp=MATRIX.with_suffix('.tmp.npy');diag=SIGNS.with_suffix('.tmp.npy')
 CACHE.mkdir(parents=True,exist_ok=True)
 bank=np.lib.format.open_memmap(tmp,'w+',dtype='f2',shape=shape)
 grid=np.lib.format.open_memmap(diag,'w+',dtype='f2',shape=(N,len(data['axis']),len(ROUTES),4))
 top=np.empty((N,len(ROUTES),len(POLICY),EXTRA),'i2');extra=np.empty((N,EXTRA),'i2')
 for i in range(0,N,144):
  index=np.arange(i,min(i+144,N));sl=slice(i,i+len(index))
  result=evaluate(data,block(data,workers,index),z['packed'][sl])
  top[sl],extra[sl],bank[sl],grid[sl]=result
  if i%2880==0:log('projecting assignment',i,len(index),round(time.time()-started,1))
 pick=np.array([1,8,N-1,1,25,0])
 result=evaluate(data,block(data,workers,pick),z['packed'][pick])
 for actual,template in zip(result,(top,extra,bank,grid),strict=True):np.testing.assert_array_equal(actual,template[pick])
 np.testing.assert_array_equal(proposals(top[pick,::-1]),extra[pick])
 bank.flush();grid.flush();del bank,grid;tmp.replace(MATRIX);diag.replace(SIGNS)
 validate(extra,z['eligible']);validate(top.reshape(-1,EXTRA),z['eligible'])
 compressed(SUPP,extra=extra,support=data['support'],reported=data['reported'],degree_controls=data['balance'])
 compressed(RAW,top=top[...,:10],views=np.array(ROUTES),roles=np.array(POLICY),axis=data['axis'])
 meta=dict(file=sha(Path(__file__)),scope=p.ROLE,labels=0,addresses=PINS[FILE.name],extra=EXTRA,shape=shape,
        features=FIELDS,routes=ROUTES,workers=pins,roster=sha(c.NOTE),matrix=sha(MATRIX),diagnostic=sha(SIGNS))
 done(TRACE.stem,[RAW,SUPP],configuration=meta,seconds=time.time()-started,
    report_support=int((data['reported']>0).sum()),measured_support=int((data['support'].sum(1)>0).sum()))
def measured():
 assert ON_CX3
 parent=json.loads(TRACE.read_text());cfg=parent['configuration']
 assert cfg['labels']==0 and cfg['file']==sha(Path(__file__))and cfg['diagnostic']==sha(SIGNS)
 for f in (SUPP,RAW):assert parent['files'][f.name]==sha(f)
 bank=BANK/'bank_later.npz';indices=read(bank,'pos','neg','ok')
 keys=np.sort(np.r_[indices['pos'],indices['neg']]);assert len(keys)==31227 and np.diff(keys).min()>0
 q,t=np.divmod(keys,TGT);axis=np.flatnonzero(indices['ok']);ix=np.searchsorted(axis,t)
 np.testing.assert_array_equal(axis[ix],t)
 grid=np.load(SIGNS,mmap_mode='r')
 assert grid.shape==(N,len(axis),len(ROUTES),4)
 packet=compressed(DIR/'analysis/measured_only.npz',q=q.astype('i4'),t=t.astype('i2'),values=grid[q,ix])
 done('assignment_measured',[packet],source=sha(Path(__file__)),parent=sha(TRACE),bank=sha(bank),total=len(q))
def fixture():
 assert not ON_CX3
 z=initialize();rng=np.random.default_rng(1303);n=16
 e=z['eligible'];axis=np.flatnonzero(e)
 support=np.zeros((TGT,2),'i4');support[axis[:-100]]=rng.integers(0,250,(len(axis)-100,2))
 x=dict(support=support,weight=support*.5,reported=support.sum(1),balance=support.sum(1)*2,axis=axis,
       address=np.full(TGT,-1,'i4'));x['address'][axis]=np.arange(len(axis))
 raw=rng.normal(size=(n,len(axis),len(m.TASKS),2)).astype('f')
 res=evaluate(x,raw,z['packed'][:n])
 for idx in (np.array([7,7,9,0,15]),np.array([5])):
  sub=evaluate(x,raw[idx],z['packed'][idx])
  for r,s in zip(res,sub):np.testing.assert_array_equal(r[idx],s)
  np.testing.assert_array_equal(proposals(sub[0][:,::-1]),sub[1])
 for t in (res[0].reshape(-1,EXTRA),res[1]):
  assert np.all(support[t].sum(-1)>0);validate(t,e)
 print('assignment projection parity',*(r.shape for r in res))
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 elif '--attach'in sys.argv:attach()
 elif '--measured'in sys.argv:measured()
 else:
  for command in ('--attach','--measured'):subprocess.run([sys.executable,'-Bu',str(Path(__file__)),command],check=True)
