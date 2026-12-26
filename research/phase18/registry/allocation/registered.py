"""Versioned early-cutoff loader. The previously sealed branch remains immutable."""
from pathlib import Path
import sys,hashlib,os
HERE2=Path(__file__).resolve().parent
EXPOSURE=HERE2.parent/'exposure'
for fn,expected in [('historical.py','d0480ae1181dd258fc2201f56b8e871d454496e60e6d499189b892a0524a7e02'),
 ('matched18.py','2e3b024df72630c0bd127a37490e05896f6cca79a14042fe42da1612a2cff552')]:
 if hashlib.sha256((EXPOSURE/fn).read_bytes()).hexdigest()!=expected:raise RuntimeError('upstream model changed')
sys.path.insert(0,str(EXPOSURE))
from matched18 import *
BEGIN=('2010_01','2012_01','2014_01')
DATES=BEGIN+WINDOWS[:-1]
FORECAST=DATES[4:]
OUT=DEST.parent/'allocation'
RELEASE='6312d202413494b1f222dccde23e4ae78419dc929625cd2a05345a6471e151f8'
if LOCAL:pin(DEST/'DELIVERY.json',RELEASE)
def dated(date):
 check(date in DATES)
 if date not in BEGIN:return cut(date)
 key='horizon_historical_'+date
 refs=item(pin(PINS_FILE,PINS))
 journal=BASE/'publication/journal'/(key+'.json')
 j=item(pin(journal,refs[key]))
 check(j['panel']==TRAIN and j['date']==date and j['geometry']==KEY_SHA)
 files={Path(key.replace(chr(92),'/')).name:pin(BASE/key.replace(chr(92),'/'),h)for key,h in j['files'].items()}
 info=load(files['early.npz'],'donors','ligand','target','response','risk','axis','cut')
 check(str(info['axis'])==AX and int(info['cut'])==int(date[:4]))
 donors=info['donors'];check(len(np.unique(donors))==len(donors)and info['risk'].shape==(N,))
 check(np.array_equal(np.unique(info['target']),np.flatnonzero(~info['risk'])))
 check(np.array_equal(np.unique(info['ligand']),np.arange(len(donors))))
 check(info['response'].min()>=0 and info['response'].max()<=1)
 m=load(files['profile.npz'],'axis','present','pointer','column','names','groups')
 check(str(m['axis'])==AX and m['present'].shape==(N,))
 check(tuple(m['names'])==('go_F','go_P','go_C','family','structural','path','keywords','category'))
 v=historical_ids()
 keys=load(pin(E/'donor_keys.npz',KEY_SHA),'conn','neutral','hfp','scaffold')
 keys={k:vals[v[donors]]for k,vals in keys.items()}
 check((keys['conn']!=b'').all()and(keys['hfp']!=b'').all())
 keys['neutral']=np.where(keys['neutral']==b'',keys['conn'],keys['neutral'])
 pin(O/'prints.npy',FP_SHA);pin(REG/'full/esm.npy',ESM_SHA)
 return NS(date=date,year=int(date[:4]),manifest=refs[key],keys=keys,files=files,history=NS(**info),
    profile=NS(**m),risk=np.flatnonzero(info['risk']),all_donors=np.flatnonzero(~info['risk']))
def cases(c):
 """For outcome scoring and next-window training, after freezing current orders."""
 ids,ix=query_registry(c)
 a=load(c.files['episodes.npz'],'pair','receptor','sign','novel','first','papers')
 check(c.date in DATES and np.array_equal(ix,np.flatnonzero(a['novel'])))
 check((a['first'][ix]>c.year).all() and (a['first'][ix]<=c.year+(1 if c.year==2014 else 2)).all())
 risk=c.history.risk[a['receptor']]
 check(np.array_equal(ix,np.unique(a['pair'][risk])))
 use=risk&np.isin(a['sign'],[0,1])
 q=np.searchsorted(ix,a['pair'][use]);t=a['receptor'][use]
 y=a['sign'][use].astype('i4')
 check(np.unique(q.astype('i8')*N+t).size==len(q))
 subset=a['papers'][np.isin(a['papers'][:,0],ix)]
 u=np.searchsorted(ix,subset[:,0]);doc=subset[:,1]
 check(len(np.unique(u))==len(ix))
 return NS(q=q,t=t,y=y,u=u,doc=doc,ids=ids,ix=ix,date=c.date,
     observed_q=np.searchsorted(ix,a['pair'][risk]),observed_t=a['receptor'][risk])

