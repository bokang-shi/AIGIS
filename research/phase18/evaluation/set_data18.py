"""Immutable, label-separated set inputs for the development admission worker."""
import hashlib,os,json,time,gc,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
LOCAL='RUN' not in os.environ
R=Path(os.environ.get('RUN',Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'))
INPUT=(R if LOCAL else R/'inputs')/'evaluation/direct_set'
ARCH=(R if LOCAL else R/'workstation')/'publication/results'
SAVE=(R/'evaluation' if LOCAL else R/'publication')/'setmodel'
ENGINE=HERE.parent/'engine'
sys.path.insert(0,str(ENGINE))
GATE='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
CERT='a18ff85c0aadba26e69128860a1963796265615e1964046dd1897e17b7e0856c'
SUP='supported_late'
HELD=('prot0','family1')
TEST=(SUP,'offaxis','offaxis_c34_clean','offaxis_natural')
ROLES=np.r_[np.ones(12,bool),np.zeros(12,bool),np.ones(24,bool)]
L=48

def log(*args):print(time.strftime('%FT%TZ',time.gmtime()),*args,flush=True)
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(path,*fields):
 with np.load(path,allow_pickle=False)as z:return {k:z[k]for k in (fields or z.files)}
def write(path,writer):
 path.parent.mkdir(exist_ok=True,parents=True)
 tmp=path.with_name(path.name+f'.tmp{os.getpid()}')
 with tmp.open('wb')as f:writer(f)
 tmp.replace(path)
def save(path,**args):write(path,lambda f:np.savez_compressed(f,**args))
def dump(path,x):
 write(path,lambda f:f.write((json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()))
def load(path):return json.loads(Path(path).read_text('utf8'))
def same(x,y):np.testing.assert_array_equal(x,y)
def authority():
 assert os.environ.get('AIGIS_X18_SCOPE')=='publication'
 config=HERE/'set_projection.json'
 assert sha(config)==CERT
 m=load(config)
 assert m['axis']==AXIS and m['guard']==GATE and tuple(m['bank'])==HELD
 assert all(not r['spans_components']and not r['spans_folds']for r in m['checks'])
 assert sha(ENGINE/'known18.py')==m['known']
 assert tuple(i['name']for i in m['inputs'])==HELD+TEST
 return {z['name']:z for z in m['inputs']}

def features(seats,chemical,cv,direct):
 """Order [12 receiver supported, 12 unsupported, 24 chemical additions].

 Padding and prior duplicates are masked from every objective and order.
 No target, ligand, assay, split or scope identifier appears in the matrix.
 """
 from known18 import known_bank
 bank=known_bank(seats,chemical,cv)
 a=seats['x'].astype('f');n=len(a)
 assert a.shape[1:]==(24,67)
 ids=np.column_stack((seats['ids'],chemical)).astype('i4')
 valid=np.ones(ids.shape,bool);valid[:,24:]=bank['valid'][:,12:]
 assert np.all(direct[ids[valid]]==np.broadcast_to(ROLES,ids.shape)[valid])
 filled=np.where(valid,ids,20429+np.arange(L)[None,:])
 assert (np.diff(np.sort(filled,axis=1),axis=1)>0).all()
 # Supply pre-existing molecular measurements for supported candidates.
 keep=[i for i,k in enumerate(bank['names'])if not k.startswith(('query_','existing_'))]
 values=bank['x'][:,:,keep]
 names=['direct','receiver','addition','sqrt_rank','rank_score','rank_nomination']
 names+=list(seats['columns'].astype(str))
 names+=['chem_'+bank['names'][k]for k in keep]
 v=np.zeros((n,L,len(names)),dtype='f')
 v[:,:,0]=ROLES;v[:,:24,1]=1;v[:,24:,2]=1
 v[:,:24,3]=1./np.sqrt(np.tile(np.arange(1.,13.),2))
 v[:,:24,4]=-np.log(np.tile(np.arange(1.,13.),2))
 v[:,:24,5]=1./np.tile(np.arange(1.,13.),2)
 v[:,:24,6:73]=a
 v[:,:12,73:]=values[:,:12];v[:,24:,73:]=values[:,12:]
 v[~valid]=0.
 assert len(set(names))==len(names) and np.isfinite(v).all()
 # A deterministic chemical prior is used only as an explicit control.
 order=bank['order']['combined']
 fixed=np.full((n,L),-1.,'f');fixed[:,:12]=order[:,:12];fixed[:,24:]=order[:,12:]
 fixed[~valid]=-1.
 chemical_rank=np.argsort(np.argsort(-fixed,axis=1,kind='stable'),axis=1,kind='stable')+1
 prior=np.where(ROLES[None,:],chemical_rank,np.broadcast_to(np.arange(L)-11,ids.shape))
 prior=np.clip(prior,1,L).astype('i1')
 ids[~valid]=-1
 return np.arcsinh(v).astype('f2'),names,ids,prior

def rows(meta,name,limit=0,include_labels=False):
 assert name in HELD+TEST and (not include_labels or name in HELD)
 m=meta[name];assert m['training']==(name in HELD)
 root=INPUT/(name+'.npz')
 assert sha(root)==m['hash']
 fields=['back','name','source','axis','direct','guard']
 if name in HELD:fields+=['fold','component','weight','clean']
 if include_labels:fields+=['q','t','y','answers','coactive','direct_measured']
 data=read(root,*fields)
 assert str(data['axis'])==AXIS and str(data['guard'])==GATE and str(data['source'])==m['source']and str(data['name'])==name
 n=m['n']if not limit else min(m['n'],limit)
 cp=ARCH/f'admission/chem_{name}.npz'
 assert sha(cp)==m['chemistry']
 chem=read(cp,'ids','features','source','axis','fit')
 assert str(chem['axis'])==AXIS and str(chem['source'])==m['source']and str(chem['fit'])==m['fit']
 assert len(chem['ids'])==len(data['back'])==m['n']
 ids=np.empty((n,L),'i2');prior=np.empty((n,L),'i1')
 names=None;start=0
 for entry,size,h in m['blocks']:
  f=ARCH/'seats'/name/entry
  assert sha(f)==h
  seats=read(f,'x','columns','ids');assert len(seats['ids'])==size
  stop=min(n,start+size);sl=slice(start,stop)
  if stop-start<size:seats={k:v[:stop-start]if k!='columns'else v for k,v in seats.items()}
  raw,cols,targets,rank=features(seats,chem['ids'][sl],chem['features'][sl],data['direct'])
  if names is None:
   names=cols;all_x=np.empty((n,L,len(names)),'f2')
  assert names==cols
  all_x[sl]=raw;ids[sl]=targets;prior[sl]=rank
  start=stop
  if start==n:break
 assert start==n
 out={k:data[k][:n]for k in ('back','component','fold','weight','clean')if k in data}
 out.update(x=all_x,ids=ids,names=names,direct=data['direct'],prior=prior)
 if include_labels:
  q=data['q'];t=data['t'];y=data['y'];assert len(q)==m['truth']and y.sum()==m['active']
  gate=q<n
  q=q[gate];t=t[gate];y=y[gate]
  assert np.isin(y,[0,1]).all()
  same(np.bincount(q[y==1],minlength=n),data['answers'][:n])
  label=np.where(ids>=0,-1,-2).astype('i1')
  match=ids[q]==t[:,None]
  assert (match.sum(1)<=1).all()
  a,b=np.nonzero(match)
  assert len(np.unique(q[a].astype('i8')*L+b))==len(a)
  label[q[a],b]=y[a]
  out.update(label=label,coactive=data['coactive'][:n],answers=data['answers'][:n],
       direct_measured=data['direct_measured'][:n])
 return out

def check_roles(x,y):
 keys=np.r_[x['component'],y['component']];fold=np.r_[x['fold'],y['fold']]
 k=np.argsort(keys)
 assert not ((keys[k][1:]==keys[k][:-1])&(fold[k][1:]!=fold[k][:-1])).any()
 assert x['names']==y['names']
 assert set(fold)<=set(range(5))

def baseline(meta,name,pack,ix):
 # Historical learned estimates never enter a training feature. At inference
 # a few reported blends can use the ranking calibrated outside this fold.
 p=ARCH/f'switch/{name}.npz'
 assert sha(p)==meta[name]['switch']
 z=read(p,'breadth','query_origin','source_sha','axis_sha256','fold')
 assert str(z['axis_sha256'])==AXIS and str(z['source_sha'])==meta[name]['source']
 same(z['query_origin'][ix],pack['back'][ix])
 if name in HELD:same(z['fold'][ix],pack['fold'][ix])
 return z['breadth'][ix].astype('i4')
if __name__=='__main__':
 m=authority()
 for name in HELD+TEST:
  x=rows(m,name,640,name in HELD)
  log(name,x['x'].shape,(x['ids']>=0).sum(),np.sum(x.get('label',np.array([]))==1),len(x['names']))

