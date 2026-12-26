"""Matched study retrieval and original-catalogue projection.

The identity gallery is fixed for all methods. Primary comparisons use
the same rank masses on 128 unique identities. Opposite directions cancel
signed supervision. The episode view is the receptor profile of the other
identities in each donor paper and endpoint, with self claims removed.
"""
from bench import *
import project_panel18 as p
from project_binary18 import RESULT,LOG,MODES as ANCHORS
from alias_projection18 import FILE,PINS
from series_paths18 import compressed,digest
from scipy import sparse
import gc,subprocess
ROUTES=ANCHORS+p.MODES
POLICY=('vote','specificity','context','weighted')
FIELDS=('report','active','weak','paper_report','paper_active','paper_weak','density','density_active','density_weak',
        'prior_probability','local_conditional','other_conditional','weighted_conditional','value','gap','residual',
        'quality','lead','spread','similarity_variance')
EXTRA=24;NATIVE=99;SIZE=NATIVE+EXTRA
RAW=p.OUTPUT/'raw.npz';SUPP=p.OUTPUT/'supplement.npz';MATRIX=p.CACHE/'roles.npy'
TRACE=REPORT/'project_attach.json';SIGNS=p.CACHE/'signs.npy'
def initialize():
 assert sha(FILE)==PINS[FILE.name]
 z=read(FILE,'eligible','packed','reverse')
 validate(z['packed'],z['eligible'],pad=True)
 assert z['packed'].shape==(N,NATIVE)and z['reverse'].shape==(N,4,72)
 return z
def read_workers(data):
 roster=sha(p.NOTE);notes={};models=[]
 rec=json.loads(LOG.read_text());cfg=rec['configuration']
 assert rec['signature']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 assert cfg['roster']==roster and cfg['source']==sha(HERE/'project_binary18.py')and cfg['labels']==0
 assert cfg['role']==p.ROLE and rec['files'][RESULT.name]==sha(RESULT)
 x=read(RESULT);notes['binary']=sha(LOG)
 held=np.flatnonzero(data['hold'])
 gallery=np.flatnonzero((data['doc_of']>=0)&~data['hold'])
 assert np.intersect1d(gallery,held).size==0
 assert digest(gallery.astype('i4'))==cfg['probe']and digest(np.flatnonzero(data['multiplicity']>0).astype('i4'))==cfg['gallery']
 for i in range(len(ANCHORS)):
  models.append({k:(v[:,i]if v.ndim==3 else v)for k,v in x.items()})
 matched=None;common=None
 for name in p.MODES:
  tag=REPORT/f'project_fit_{name}.json'
  packet=p.OUTPUT/f'nearest_{name}.npz'
  r=json.loads(tag.read_text());spec=r['configuration']
  assert r['signature']==hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
  assert spec['name']==name and spec['roster']==roster and spec['labels']==0 and spec['role']==p.ROLE
  assert spec['code']==sha(HERE/'project_fit18.py')and spec['model']==sha(HERE/'project_model18.py')
  assert spec['search']==sha(HERE/'project_search18.py')and spec['base']==sha(HERE/'motif_model18.py')
  assert r['files'][packet.name]==sha(packet)and r['eligible_history']==447419
  assert max(r['parity'].values())<.00005
  history=r['training']['trace']
  assert len(history)==16 and all(s['source']==[65536,65536]for s in history)
  assert all(np.isfinite(s['trace']).all()for s in history)
  shape=[spec[u]for u in ('batch','epochs','seed','width','temperature','dictionaries','sparse_updates','amp','vocabulary')]
  if common is None:common=shape
  assert shape==common
  roster_ids=[(s['layout'],s['tag'])for s in history]
  if name=='observed':matched=roster_ids
  if name=='reassigned':assert matched==roster_ids
  if name=='scaffold':assert all(s['identical_scaffolds']==0 for s in history)
  models.append(read(packet));notes[name]=sha(tag)
 for name,x in zip(ROUTES,models,strict=True):
  np.testing.assert_array_equal(x['history'],held);np.testing.assert_array_equal(x['doc'],data['doc_of'][held])
  np.testing.assert_array_equal(x['available'],np.isin(x['doc'],data['doc_of'][gallery]))
  assert x['probe_peers'].shape==(len(held),32)and x['similarity'].shape==x['ids'].shape==(N,128)
  assert (data['multiplicity'][x['ids']]>0).all()and np.isin(x['probe_peers'],gallery).all()
  np.testing.assert_array_equal(x['matched'],data['doc_of'][x['probe_peers']]==x['doc'][:,None])
  for tag in ('probe_peers','ids'):assert np.all(np.diff(np.sort(x[tag],axis=1),axis=1)>0)
  for tag in ('probe_scores','similarity'):assert np.isfinite(x[tag]).all()and np.all(np.diff(x[tag],axis=1)<=0)
 return models,notes
def links(data):
 # Distinct molecule-target cells. A conflict is a report with no usable sign.
 i=data['identity'].astype('i8');e=data['doc'].astype('i8')*2+data['endpoint']
 axis=np.flatnonzero(data['eligible']);j=np.searchsorted(axis,data['target']);y=data['sign']
 n=len(data['mol']);k=len(axis)
 assert np.array_equal(axis[j],data['target'])
 key,r=np.unique(i*k+j,return_inverse=True);r=r.ravel()
 source,col=np.divmod(key,k)
 high=np.bincount(r,weights=y==1)>0;low=np.bincount(r,weights=y==0)>0
 conflict=np.bincount(r,weights=y<0)>0
 positive=high&~low&~conflict;weak=low&~high&~conflict
 mass=np.bincount(source,minlength=n)[source].astype('f')**-.35
 def matrix(a,b,h,w):return sparse.csr_matrix((h,(a,b)),shape=w)
 observed=sparse.hstack([matrix(source,col,mass*v,(n,k)) for v in (np.ones(len(col),'f'),positive,weak)],format='csr')
 observed.eliminate_zeros()
 support=np.stack([np.bincount(col[keep],minlength=k)for keep in (positive,weak)],axis=1).astype('i4')
 # Episode cells are distinct after project_panel18's exact duplicate checks.
 pairs,ix,count=np.unique(e*n+i,return_inverse=True,return_counts=True);ix=ix.ravel()
 doc,lig=np.divmod(pairs,n)
 _,unit,degree=np.unique(doc,return_inverse=True,return_counts=True);unit=unit.ravel()
 total=np.bincount(lig,weights=degree[unit]>1,minlength=n)
 weight=(degree[unit]>1)/(degree[unit]-1).clip(min=1)/total[lig].clip(min=1)
 within=count[ix].astype('d')**-.35
 u=len(unit)
 self_claim=sparse.hstack([matrix(ix,j,within*v,(u,k))for v in (np.ones(len(j),'f'),y==1,y==0)],format='csr')
 self_claim.eliminate_zeros()
 parent=matrix(unit,np.arange(u),np.ones(u),(len(degree),u))
 mixture=matrix(lig,unit,weight,(n,len(degree)))
 own=matrix(lig,np.arange(u),weight,(n,u))
 peers=(mixture@(parent@self_claim)-own@self_claim).tocsr()
 assert peers.data.min(initial=0.)>-.000001
 peers.data[peers.data<1.e-9]=0.;peers.eliminate_zeros()
 peers=peers.astype('f');peers.sort_indices()
 assert np.array_equal(np.diff(peers.indptr)>0,total>0)
 assert not np.any((np.diff(observed.indptr)>0)!=(data['multiplicity']>0))
 # Global prior supplies one shared, tiny strictly ordered fallback even
 # when no neighbour supports a receptor. Record every fallback explicitly.
 a,b=support.astype('f').T
 base=(a+1.5)/(a+b+3.)
 prior=(a+1.)/(a.sum()+k)
 notes=dict(cells=len(key),positive=int(positive.sum()),weak=int(weak.sum()),unsigned=int((~(positive|weak)).sum()),
  episodes=len(degree),repeated=int((degree>1).sum()),ligand_episodes=u,peer_supported=int((total>0).sum()),
  signed_fraction=float((positive|weak).mean()))
 return dict(direct=observed,paper=peers,prior=prior,mean=base,support=support,axis=axis),notes
def aggregate(ids,scores,x):
 n,h=ids.shape;k=len(x['axis'])
 r=1./(2.+np.arange(h,dtype='f'))**1.24;r/=r.sum()
 c=np.broadcast_to(r,ids.shape)
 u=np.exp((scores-scores[:,:1])/.05)*np.sqrt(r)
 u/=u.sum(1,keepdims=True)
 def apply(v,source):
  # Sorting a CSR can modify both its values and column array in place.
  # Never alias the frozen rank or weight inputs between these projections.
  w=sparse.csr_matrix((np.ascontiguousarray(v).ravel().copy(),ids.ravel().copy(),np.arange(n+1)*h),shape=(n,x['direct'].shape[0]))
  w.sort_indices()
  return np.split((w@source).toarray(),3,axis=1)
 seen,positive,weak=apply(c,x['direct'])
 offered,active,low=apply(c,x['paper'])
 dense,high,bad=apply(u,x['direct'])
 base=x['mean'];mu=x['prior']*1.e-5
 def conditional(pos,neg):
  return (pos+.021*base)/(pos+neg+.021)
 sign=conditional(positive,weak)
 peer=conditional(active,low)
 power=conditional(high,bad)
 # Report and sign are separated. A peer profile can nominate an unseen
 # reporter while measured weak neighbours suppress that candidate.
 proposal=(.58*positive+.22*seen*sign+.13*active+.07*offered*peer)*(.5+.5*sign)
 rank=proposal+mu
 direct=positive+mu
 filtered=(.69*positive+.31*seen*sign)*(.44+.56*sign)+mu
 soft=(.70*high+.30*dense*power)*(.44+.56*power)+mu
 shifted=np.log(rank)-np.log(rank.max(1,keepdims=True))
 gap=np.log(rank)-np.log(np.partition(rank,-10,axis=1)[:,-10:-9])
 concentrations=(scores[:,0],scores[:,0]-scores[:,1],scores[:,0]-scores[:,-1],np.std(scores,axis=1))
 vals=(seen,positive,weak,offered,active,low,dense,high,bad,np.broadcast_to(base,(n,k)),sign,peer,power,
    shifted,gap,active-positive)+tuple(np.broadcast_to(v[:,None],(n,k))for v in concentrations)
 decisions=(direct,filtered,rank,soft)
 return np.stack(vals,axis=-1),np.stack(decisions,axis=1),np.stack([(s<=mu)&(s>=0.)for s in decisions],axis=1)
def proposals(index):
 v=index[:,:,[0,2]]
 n=len(index);key=(TGT*np.arange(n,dtype='i8')[:,None,None,None]+v).ravel()
 weights=np.broadcast_to(2./(2.+np.arange(v.shape[-1])),v.shape)
 ballot=np.bincount(key,weights=weights.ravel(),minlength=n*TGT).reshape(n,TGT)
 top=np.argsort(-np.round(ballot,10),axis=1,kind='stable')[:,:EXTRA]
 assert np.all(take(ballot,top)>0)
 return top.astype('i2')
def attach():
 assert ON_CX3
 start=time.time();data,_=p.verified();z=initialize()
 np.testing.assert_array_equal(z['eligible'],data['eligible'])
 items,pins=read_workers(data)
 graph,stats=links(data);axis=graph['axis'];log('registered document votes',stats)
 shape=(N,SIZE,len(ROUTES),len(FIELDS))
 p.CACHE.mkdir(parents=True,exist_ok=True)
 tmp=MATRIX.with_suffix('.tmp.npy');diag=SIGNS.with_suffix('.tmp.npy')
 bank=np.lib.format.open_memmap(tmp,'w+',dtype='f2',shape=shape)
 cond=np.lib.format.open_memmap(diag,'w+',dtype='f2',shape=(N,len(axis),len(ROUTES),3))
 orders=np.empty((N,len(ROUTES),len(POLICY),EXTRA),'i2');fallback=np.empty((*orders.shape[:-1],10),bool)
 extra=np.empty((N,EXTRA),'i2')
 addr=np.full(TGT,-1,'i4');addr[axis]=np.arange(len(axis))
 for start0 in range(0,N,144):
  sl=slice(start0,min(N,start0+144));values=[]
  for j,rec in enumerate(items):
   v,scores,missing=aggregate(rec['ids'][sl],rec['similarity'][sl],graph)
   assert v.shape[-1]==len(FIELDS)and np.isfinite(v).all()
   values.append(v);cond[sl,:,j]=v[:,:,10:13]
   rank=np.argsort(-scores,axis=2,kind='stable')[:,:,:EXTRA]
   orders[sl,j]=axis[rank]
   fallback[sl,j]=np.take_along_axis(missing,rank[:,:,:10],axis=2)
  extra[sl]=proposals(orders[sl])
  all0=np.column_stack((z['packed'][sl],extra[sl]))
  lookup=addr[all0];assert (lookup[all0>=0]>=0).all()
  for j,v in enumerate(values):
   s=v[np.arange(len(all0))[:,None],lookup];s[all0<0]=0.;bank[sl,:,j]=s
  if start0%2880==0:log('document evidence and scores',sl.stop,N,round(time.time()-start,1))
 pick=np.array([1,8,N-1,1,25,0]);np.testing.assert_array_equal(proposals(orders[pick,::-1]),extra[pick])
 for j,rec in enumerate(items):
  v,score,_=aggregate(rec['ids'][pick],rec['similarity'][pick],graph)
  check=axis[np.argsort(-score,axis=2,kind='stable')[:,:,:EXTRA]]
  np.testing.assert_array_equal(check,orders[pick,j])
  np.testing.assert_array_equal(v[:,:,10:13].astype('f2'),cond[pick,:,j])
 bank.flush();cond.flush();del bank,cond;tmp.replace(MATRIX);diag.replace(SIGNS)
 validate(extra,z['eligible']);validate(orders.reshape(-1,EXTRA),z['eligible'])
 s=np.zeros((TGT,2),'i4');s[axis]=graph['support']
 compressed(SUPP,extra=extra,support=s)
 for key in ('history','doc','available'):
  for rec in items[1:]:np.testing.assert_array_equal(rec[key],items[0][key])
 probe={key:items[0][key]for key in ('history','doc','available')}
 compressed(RAW,top=orders[...,:10],fallback=fallback,views=np.array(ROUTES),roles=np.array(POLICY),
     matched=np.stack([rec['matched']for rec in items],axis=1),**probe)
 cfg=dict(file=sha(Path(__file__)),scope=p.ROLE,labels=0,addresses=PINS[FILE.name],extra=EXTRA,shape=shape,
         features=FIELDS,routes=ROUTES,worker=pins,roster=sha(p.NOTE),matrix=sha(MATRIX),diagnostic=sha(SIGNS))
 done(TRACE.stem,[RAW,SUPP],configuration=cfg,history=stats,seconds=time.time()-start)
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
 assert grid.shape==(N,len(axis),len(ROUTES),3)
 packet=compressed(p.OUTPUT/'analysis/measured_only.npz',q=q.astype('i4'),t=t.astype('i2'),values=grid[q,ix])
 done('project_measured',[packet],source=sha(Path(__file__)),parent=sha(TRACE),bank=sha(bank),total=len(q),read_only=True)
def fixture():
 assert not ON_CX3
 # Check the leave-one-alias-out calculation against hand-computed examples.
 d=dict(mol=np.arange(4),eligible=np.array([True,True,True]),identity=np.array([0,0,1,2,2,3]),
    target=np.array([0,1,2,0,1,2]),doc=np.array([0,0,0,1,1,1]),endpoint=np.zeros(6,'i4'),
    sign=np.array([1,0,1,0,-1,0]),multiplicity=np.ones(4))
 x,_=links(d)
 raw=x['direct'].toarray();other=x['paper'].toarray()
 np.testing.assert_allclose(other,raw[[1,0,3,2]],atol=1.e-6)
 z,_=p.register();graph,stats=links(z)
 log('validated C/P23 identity groups',stats)
 rng=np.random.default_rng(4923)
 active=np.flatnonzero(z['multiplicity']>0)
 ids=np.array([rng.choice(active,128,replace=False)for _ in range(26)]).astype('i4')
 s=-np.sort(-rng.uniform(-.1,1.,size=ids.shape).astype('f'),1)
 before=ids.copy();old=s.copy()
 values,probs,fallback=aggregate(ids,s,graph)
 np.testing.assert_array_equal(before,ids);np.testing.assert_array_equal(old,s)
 assert np.isfinite(values).all()and values.shape==(26,2117,len(FIELDS))
 k=np.array([1,5,1,3]);sub,part,pad=aggregate(ids[k],s[k],graph)
 np.testing.assert_array_equal(sub,values[k]);np.testing.assert_array_equal(part,probs[k])
 np.testing.assert_array_equal(pad,fallback[k])
 top=graph['axis'][np.argsort(-probs,axis=2,kind='stable')[:,:,:EXTRA]]
 layouts=np.stack([top]*len(ROUTES),axis=1)
 print('verified common proposals',proposals(layouts).shape)
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 elif '--attach'in sys.argv:attach()
 elif '--measured'in sys.argv:measured()
 else:
  for command in ('--attach','--measured'):subprocess.run([sys.executable,'-Bu',str(Path(__file__)),command],check=True)
