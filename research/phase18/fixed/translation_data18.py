"""Original human benchmark. Estimate a broad-association observation channel.

Broad B is positive-only, W-positive may denote ≤10 uM or a relative effect.
Neither is treated as a strict C/P23 activity measurement in the channel.
Equivalence is radius-two fingerprint identity, not verified stereochemistry.
"""
from bench import *
from series_paths18 import digest,compressed
import gc
BASE=(RUN/'inputs/fixed' if ON_CX3 else OUT)
SRC=BASE/'breadth/registration.npz'
REF='3e547255bb08882499b6ea418620a41f39a93f0a7d6a6bdd487c66949235620b'
FPIN='d83df462fa57003507cdab09ea44eb305c76574ce1f877e236ee5a7c71d39200'
QPIN='e87faab2d88c1b4eca7fc1d6cb616ce165332d02e8b36cec5b29cc7003b3dbd3'
QUERY=(BASE if ON_CX3 else BASE/'direction')/'direction18.npz'
P=OUT/'translation';CACHE=(Path(os.environ['SCR'])/'fixed'if ON_CX3 else OUT)/'translation/work'
FITS=MODELS/'translation';BINARY=P/'cohort.npz';RECEIPT=REPORT/'translation_cohort.json'
MATRIX=CACHE/'historical.npy';SEED=623389
RELEASE='Original development only, 18324 later queries. Unscreened broader history. No held labels.'
def raw():
 assert sha(SRC)==REF and sha(QUERY)==QPIN
 bank=read(SRC);q=read(QUERY,'fp','eligible')
 assert np.array_equal(q['eligible'],bank['eligible'])and bank['eligible'].sum()==2117
 assert bank['keep'].all()and bank['group'].shape==(1401655,)and len(bank['q'])==3176598
 assert bank['source'].max()==3 and bank['sign'][bank['source']==2].all()
 return bank,q['fp']
def collapse(bank):
 # Preserve reports and opposing measurements. Do not count duplicated
 # activity in two historical sources as independent active examples.
 group=bank['group'];q=bank['q'];t=bank['t'];s=bank['source'];y=bank['sign']
 assert np.all(bank['eligible'][t])and np.isin(y,[0,1]).all()and s.min()==0
 key=group[q].astype('i8')*TGT+t
 uniques,inverse=np.unique(key,return_inverse=True)
 code=np.zeros(len(uniques),'u1');mask=np.zeros_like(code)
 np.bitwise_or.at(code,inverse,1<<np.where(s<2,y,np.where(s==2,2,y+3)))
 np.bitwise_or.at(mask,inverse,1<<s)
 alias,which,counts=np.unique(uniques//TGT,return_inverse=True,return_counts=True)
 first=np.full(1+int(group.max()),len(group),'i4')
 np.minimum.at(first,group[q],q)
 group_index=first[alias];assert np.array_equal(alias,group[group_index])
 # C signs 0 both missing, 1 weak, 2 active, 3 inconsistent within alias.
 # B/W 0 missing, 1 B alone, 2 W-, 3 W- and B, 4 W+, 5 W+ and B,
 # 6/7 opposing W signs. Retain these as reports, without resolving signs.
 observed=code%4;broad=code//4
 assert ((observed>0)==(mask&3>0)).all()and ((broad>0)==(mask&12>0)).all()
 assert (code>0).all()and code.max()<=31
 eligible=bank['eligible'];axis=np.flatnonzero(eligible).astype('i2');address=np.full(TGT,-1,'i2')
 address[axis]=np.arange(len(axis))
 target=address[uniques%TGT]
 assert ((target>=0)&(target<len(axis))).all()
 assert (counts>0).all()and len(alias)==956910
 # One assignment per historical alias and target with all source flags.
 return dict(axis=axis,representative=group_index,alias=alias.astype('i4'),offset=np.r_[0,np.cumsum(counts)].astype('i4'),
    target=target,group=which.reshape(-1).astype('i4'),observed=observed,broad=broad,source=mask,
    counts=np.bincount(code,minlength=32))
def measure(m):
 c=m['observed'];b=m['broad'];t=m['target'];source=m['source'];n=len(m['axis'])
 assert np.sum((c>0)&(b>=2))==380097 and np.sum((c>0)&(b%2==1))==322366
 assert np.sum((b%2==1)&(b>=2))==547173
 roles=np.bincount(m['group'],weights=(c>0),minlength=len(m['alias']))
 return dict(representatives=len(roles),measured=int((roles>0).sum()),pairs=len(c),sources=np.bincount(source).tolist(),
    active=int((c==2).sum()),weak=int((c==1).sum()),conflicts=int((c==3).sum()),broad_only=int((c==0).sum()),
    transfer_eligible=int(((c==0)&(b>=1)&(b<=5)).sum()),overlap=int((np.isin(c,[1,2])&np.isin(b,[1,2,3,4,5])).sum()),
    codes=m['counts'].tolist(),c_targets=np.unique(t[c>0]).size,union_targets=n)
def permute(t,y,s,rng):
 # Keep receptor x measured source x sign totals. Reassign signs within
 # overlap only, leaving the full measured-only objective identical.
 key=t.astype('i4')*4+(s%4);u,inv,count=np.unique(key,return_inverse=True,return_counts=True)
 rng=rng if isinstance(rng,np.random.Generator)else np.random.default_rng(rng)
 order=np.lexsort((rng.random(len(t)),inv));start=np.cumsum(count)-count
 destination=np.argsort(inv,kind='stable')
 assert np.array_equal(inv[order],inv[destination])
 out=np.empty_like(y);out[destination]=y[order]
 assert np.array_equal(np.bincount(key,weights=out),np.bincount(key,weights=y))
 return out
def estimate(m,keep=None,shuffle=None):
 c=m['observed'];b=m['broad'];t=m['target'];s=m['source'];n=len(m['axis'])
 ok=((c==1)|(c==2))&(b>=1)&(b<=5)
 if keep is not None:ok&=keep
 y=c[ok].astype('i4')-1;target=t[ok].astype('i4');panel=b[ok]-1
 if shuffle is not None:y=permute(target,y,s[ok],shuffle)
 tab=np.bincount((target*2+y)*5+panel,minlength=n*10).reshape(n,2,5).astype('d')
 common=tab.sum(0)+.5;common/=common.sum(axis=1,keepdims=True)
 # Empirical Bayes with twenty-four global pseudo-observations per sign.
 prob=tab+24.*common;prob/=prob.sum(axis=2,keepdims=True)
 log_ratio=np.log(prob[:,1]/prob[:,0]).clip(-4.5,4.5)
 assert np.allclose(prob.sum(2),1.)and np.isfinite(log_ratio).all()
 return tab,np.pad(log_ratio,((0,0),(1,2))).astype('f')
def history_test(m):
 from scipy.special import expit
 from sklearn.metrics import roc_auc_score
 c=m['observed'];b=m['broad'];t=m['target'];n=len(m['axis'])
 mask=((c==1)|(c==2))&(b>=1)&(b<=5)
 fold=np.random.default_rng(SEED).integers(0,5,size=len(m['alias']))[m['group']]
 y=c[mask]==2
 values=np.full((len(c),4),np.nan,'f')
 for k in range(5):
  train=fold!=k;valid=np.flatnonzero((~train)&mask)
  assert not np.intersect1d(m['group'][valid],m['group'][train&mask]).size
  tab,channel=estimate(m,train)
  rand,control=estimate(m,train,SEED+k)
  np.testing.assert_array_equal(tab.sum(2),rand.sum(2))
  mass=tab.sum(2)+2.
  base=np.log(mass[:,1]/mass[:,0])[t[valid]]
  values[valid]=np.stack([base,base+np.choose(b[valid],[0.,0.,-2.,-2.,2.,2.]),
    base+control[t[valid],b[valid]],base+channel[t[valid],b[valid]]],axis=1)
 assert np.isfinite(values[mask]).all()and np.isnan(values[~mask]).all()
 rows=[]
 for j,method in enumerate(['target_rate','broad_binary','reassigned','likelihood']):
  v=values[mask,j].astype('d')
  rows.append(dict(method=method,pairs=len(y),active=int(y.sum()),queries=np.unique(m['group'][mask]).size,
    groups=5,auc=roc_auc_score(y,v),binary_log_loss=np.logaddexp(0.,np.where(y,-v,v)).mean(),brier=((expit(v)-y)**2).mean()))
 return rows
def channels(m):
 tab,main=estimate(m);random,null=estimate(m,shuffle=SEED)
 np.testing.assert_array_equal(tab.sum(2),random.sum(2))
 assert np.sum(abs(tab-random))>1000
 m['odds']=main;m['control']=null;m['overlap']=tab.astype('i4');m['reassigned']=random.astype('i4')
 return [dict(broad=j+1,weak=int(w),active=int(a),active_fraction=float(a/(a+w)),
   p10=float(np.quantile(main[:,j+1],.1)),median=float(np.median(main[:,j+1])),p90=float(np.quantile(main[:,j+1],.9)))
   for j,(w,a)in enumerate(tab.sum(0).T)]
def audit():
 bank,q=raw()
 m=collapse(bank);meta=measure(m)
 rows=channels(m);scores=history_test(m)
 log('union',meta);log('rates',rows);log('transfer diagnostic',scores)
 return bank,q,m,meta,rows,scores
def inputs(bank):
 # The full hash includes all 1.4M source addresses in the historical order.
 # Prefer the provisioned broadcast file. Read the same rows from packed
 # public-archive blocks if the separate accelerator cache is unavailable.
 start=time.time();folder=Path(os.environ['WORK'])/'phase17/input'
 a=np.load(folder/'measured.npy',mmap_mode='r')
 assert a.shape==(658360,5,256)and a.dtype==np.uint8
 x=np.empty((1401655,5,256),'u1');x[:len(a)]=a;del a
 broad=folder/'broad.npy';z=np.load(broad,mmap_mode='r')if broad.exists()else None
 if z is not None and z.shape==(743295,5,256)and z.dtype==np.uint8:
  x[658360:]=z
  if digest(x)==FPIN:return x
 keys=bank['raw']
 for start in np.unique(keys//8192)*8192:
  i,j=np.searchsorted(keys,[start,start+8192]);index=keys[i:j]-start
  p=Path(os.environ['WORK'])/'resources/phase13_2026-12-18/competition/outputs/breadth/blocks'/f'{start:07d}.npz'
  v=read(p,'x','valid');assert v['valid'][index].all()
  x[658360+i:658360+j]=v['x'][index]
 assert digest(x)==FPIN
 return x
def verify(m,x,q,bank):
 assert x.shape==(1401655,5,256) and q.shape==(N,5,256)
 # Explicit byte equality, separate primary and all-five-view aliases.
 query={r.tobytes()for r in q[:,0]};assert len(query)==17603
 representative=m['representative']
 mark=np.full(len(bank['group']),-1,'i4');mark[m['alias']]=representative
 changed=0;n=0
 for i in range(0,len(x),8192):
  r=x[i:i+8192]
  assert not any(v.tobytes()in query for v in r[:,0])
  idx=mark[bank['group'][i:i+len(r)]]
  ok=idx>=0;orig=x[idx[ok]]
  assert np.array_equal(orig[:,0],r[ok,0])
  changed+=int(np.any(orig!=r[ok],axis=(1,2)).sum());n+=int(ok.sum())
 return dict(primary_identical=int(n),other_view_differences=int(changed),queries=N,distinct_query_fingerprints=len(query),matches=0)
def process():
 assert ON_CX3
 operation=time.time();bank,q,m,meta,rows,scores=audit()
 data=inputs(bank);check=verify(m,data,q,bank)
 x=np.ascontiguousarray(data[m['representative']]);del data;gc.collect()
 assert x.shape==(956910,5,256)and digest(q)==digest(read(QUERY,'fp')['fp'])
 atomic(MATRIX,lambda f:np.save(f,x))
 assert digest(np.load(MATRIX,mmap_mode='r'))==digest(x)
 matrix=digest(x)
 out=compressed(BINARY,**m);files=[out,table('translation_noise',rows),table('translation_history',scores)]
 done('translation_cohort',files,scope=RELEASE,inputs=REF,full=FPIN,source=sha(Path(__file__)),labels=0,query=QPIN,
  registration=meta,identities=check,training=matrix,pack_hash=sha(MATRIX),seconds=time.time()-operation,
  warning='Proxy agreement in training overlap. No guarantee of same selection mechanism outside the overlap.')
 log('cohort verified',check)
if __name__=='__main__':
 if '--audit'in sys.argv:audit()
 else:process()
