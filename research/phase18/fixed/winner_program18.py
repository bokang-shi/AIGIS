"""Programme and scaffold deletion experiment for hard winner reversals.

Only historical C/P23 measurements supply experimental features. A single
registered neutral-identity match is excluded from all reversals. Neither
assigned development targets nor incumbent decisions are read here.
"""
from bench import *
from series_paths18 import digest,compressed
import project_panel18 as panel
from scipy.sparse import load_npz
import gc
HERE0=HERE
FIXED=RUN/'inputs/fixed'if ON_CX3 else B
PFAM=(FIXED if ON_CX3 else B.parent/'registry/full')/'legacy_pfam.npz'
UNION=(FIXED if ON_CX3 else B/'breadth/concordance')/'ligand_projection.npz'
NEIGHBORS=OUT/'series/original/banks/interval_6.npz'
SECURE=OUT/'atom/partners.npz'
HIST=OUT/'winner';MODELDIR=MODELS/'winner'
RECEIPT=REPORT/'winner_sources.json'
PACK=HIST/'evidence.npz'
PINS=dict(axis='6c139e685ea1ff2a028f00a7dea34b43470b6797bb88be37dbe7de4d9f0a1eeb',
 slates='e0867f0ad36ee808780888d12474496572fc07c7deb2ecdb944d88f04da6ef0a',
 archive='0d0af65bf6e2173091c148edcbca8936a3ab56837e355d682019e4dd034380be',
 groups='cab585ee49067bb234f1c82e3d1673f3d128de82159b1afb6bca2670b37d7ff1',
 guard='c94f71edd070420fd668a5bb084bd876f0d3130ecafe516e52fef2d90e23a8d8',
 neighbors='eae39059d06511da6ce2c48091fa5d92c00e88d8a60f7a90a8988d8649b68a5b')
SEED=1223023
ACTIVE=('activity','weak','assay')
UNITS=('paper','scaffold')
BASE=('strength','identity_peak','effective_ligands','survives_deletion')
BLOCK=('dominant','remaining','remaining_fraction','effective','dominance','second','log_support')
TAGS0=tuple(a+'_'+k for a in ACTIVE for k in BASE)
TAGS=tuple(a+'_'+c+'_'+k for a in ACTIVE for c in UNITS for k in BLOCK)
TOPS=tuple(a+'_'+c for a in ACTIVE for c in UNITS)
SOURCE=('winner_program18','project_panel18','series_paths18','bench')
def checks():
 assert sha(UNION)==PINS['slates']and sha(panel.NOTE)==PINS['archive']and sha(panel.WIDE)==PINS['groups']and sha(PFAM)==PINS['axis']
 w=REPORT/'atom_registration.json';r=REPORT/'series_wide_neighbors_6.json'
 assert sha(w)==PINS['guard']and sha(r)==PINS['neighbors']
 g=json.loads(w.read_text());s=json.loads(r.read_text())
 assert sha(SECURE)==g['files'][SECURE.name]and g['outcomes']==0
 assert sha(NEIGHBORS)==s['files'][NEIGHBORS.name]and s['configuration']['band']['spec']=='original_cp'
 m=read(SECURE,'guard')['guard']
 assert m.shape==(N,2)and m.sum()==1
 return ~m.any(1)
def families():
 assert sha(PFAM)==PINS['axis']
 x=load_npz(PFAM).astype('i4').tocsr()
 assert x.shape==(TGT,9975)and x.nnz==5677
 assert np.all(x.data==1)
 return x
def shuffle(h):
 # Reassign paper/scaffold as one matched pair. Preserve the receptor,
 # source partition, endpoint and sign of each record, and ligand chemistry.
 m=h['identity'];d=h['doc'];s=h['sign'];e=h['endpoint'];t=h['target'].astype('i8')
 key=((t*2+(d>=19053))*2+e)*3+s+1
 n=len(key);rng=np.random.default_rng(SEED)
 order=np.lexsort((rng.random(n),key))
 tags,starts,count=np.unique(key[order],return_index=True,return_counts=True)
 shift=rng.integers(1,np.maximum(count,2))
 pos=np.repeat(starts,count)
 source=np.empty(n,'i4')
 source[order]=order[pos+(np.arange(n)-pos+np.repeat(shift,count))%np.repeat(count,count)]
 np.testing.assert_array_equal(np.sort(source),np.arange(n))
 np.testing.assert_array_equal(key[source],key)
 ok=count>1
 assert (source!=np.arange(n)).sum()==count[ok].sum()
 scaffold=h['scaffold'][m].astype('i8')
 scaffold=np.where(scaffold<0,1000000+m,scaffold)
 true=np.column_stack((d,scaffold)).astype('i4')
 both=np.stack((true,true[source]),axis=-1)
 audit=dict(events=n,strata=len(tags),permutable=int(count[ok].sum()),reassigned_doc=int((d!=d[source]).sum()),
    changed_scaffold=int((scaffold!=scaffold[source]).sum()),permutation=digest(source),mask=digest(key),seed=SEED)
 return both,audit
def chemistry(neigh,w,rows):
 # One copy of any connected identity in a channel. Its strength reflects
 # that channel's neighbourhood radius and the winner's relative distance.
 n=len(rows);count=1+int(w.max());parts=[];norm=[]
 for j,key in enumerate(('binary','binary','stereo','features','core')):
  ids=neigh[key+'_id'][rows];scores=neigh[key+'_sim'][rows]
  if j<2:ids,scores=ids[:,j],scores[:,j]
  assert scores.ndim==2 and np.isfinite(scores).all()and ids.shape==scores.shape
  assert (ids<0).sum()==(scores[ids<0]==0.).sum()and np.all(np.diff(scores,1)<=1.e-6)
  r=np.arange(ids.shape[1]);valid=ids>=0
  width=(scores[:,:1]-scores[:,29:30]).clip(.03,.6)
  s=np.exp(2.15*(scores-scores[:,:1])/width)*(9./(9.+r[None,:]))
  q=np.arange(n,dtype='i8')[:,None]
  address=(q*count+w[ids])[valid]
  keys,ix=np.unique(address,return_inverse=True)
  best=np.zeros(len(keys),'d');np.maximum.at(best,ix.reshape(-1),s[valid])
  x=keys//count;den=np.bincount(x,weights=best,minlength=n)
  parts.append(keys);norm.append(best/den[x].clip(1.e-12))
 addresses=np.concatenate(parts);packed,slot=np.unique(addresses,return_inverse=True)
 values=np.bincount(slot.ravel(),weights=np.concatenate(norm))/len(parts)
 assert np.isfinite(values).all()
 return packed//count,packed%count,values
def offsets(h):
 idx=h['identity']
 assert np.all(np.diff(idx)>=0)
 n=len(h['scaffold'])
 start=np.r_[0,np.cumsum(np.bincount(idx,minlength=n))]
 return np.column_stack((start[:-1],np.diff(start)))
def deposit(codes,base,p,normalizer,dim,transform):
 # Collapse programmes before measuring support. Sum every ligand's
 # contribution once per identity regardless of source multiplicity.
 scale=transform
 keys,iv=np.unique(base*scale+codes,return_inverse=True)
 pos=keys//scale;d=np.bincount(iv.ravel(),weights=p)
 mass=np.bincount(pos,weights=d,minlength=dim)
 np.testing.assert_allclose(mass,normalizer,rtol=1.e-9,atol=1.e-10)
 hi=np.zeros(dim);second=np.zeros(dim);head=np.full(dim,-1,'i4')
 order=np.lexsort((keys,-d,pos));x=pos[order]
 if len(x):
  q,index,count=np.unique(x,return_index=True,return_counts=True);win=order[index]
  hi[q]=d[win];head[q]=keys[win]%scale
  m=count>=2;second[q[m]]=d[order[index[m]+1]]
 count=np.bincount(pos,minlength=dim)
 sq=np.bincount(pos,weights=d*d,minlength=dim)
 remaining=np.maximum(mass-hi,0.)
 out=(np.log1p(2500.*hi),np.log1p(2500.*remaining),remaining/(mass+1.e-6),
      np.log1p(mass**2/(sq+1.e-12)),hi/(mass+1.e-6),np.log1p(2500.*second),np.log1p(count))
 return np.stack(out,axis=1).astype('f'),head
def evaluate(h,w,neighbors,columns,address,pieces,rows):
 ids=address[rows];dim=ids.size
 lookup=np.full((len(rows),TGT),-1,'i4');ii,jj=np.where(ids>=0)
 lookup[ii,ids[ii,jj]]=ii*ids.shape[1]+jj
 q,m,v=chemistry(neighbors,w,rows)
 first,count=pieces[m].T
 order=np.repeat(np.arange(len(q)),count)
 task=np.arange(len(order))+np.repeat(first-np.r_[0,np.cumsum(count)[:-1]],count)
 local=lookup[q[order],h['target'][task]]
 yes=local>=0;task=task[yes];local=local[yes].astype('i8');member=order[yes]
 weight=v[member]/np.maximum(1,count[member])**.42
 shape=(*ids.shape,)
 signal=[];effects=[];dominants=[]
 for channel in (1,0,2):
  ok=(h['sign'][task]==channel)if channel!=2 else np.ones(len(task),bool)
  pos=task[ok];slot=local[ok];event=member[ok];strength=weight[ok]
  # Divide out duplicate records for the same ligand, protein and sign.
  packed,iv=np.unique(slot*len(q)+event,return_inverse=True);iv=iv.ravel()
  mass=strength/np.bincount(iv)[iv]
  byid=np.bincount(iv,weights=mass);cell=packed//len(q)
  total=np.bincount(cell,weights=byid,minlength=dim)
  hi=np.zeros(dim);np.maximum.at(hi,cell,byid)
  sq=np.bincount(cell,weights=byid**2,minlength=dim)
  remaining=np.maximum(0.,total-hi)
  base=(np.log1p(2500.*total),np.log1p(2500.*hi),np.log1p(total**2/(sq+1.e-12)),np.log1p(2500.*remaining))
  signal.append(np.stack(base,axis=1).astype('f'))
  for unit in range(len(UNITS)):
   layers=[];top=[]
   for matched in range(2):
    key=columns[pos,unit,matched].astype('i8')
    val,code=deposit(key,slot,mass,total,dim,2000000)
    layers.append(val);top.append(code)
   effects.append(np.stack(layers,axis=-1));dominants.append(np.stack(top,axis=-1))
 return dict(signal=np.column_stack(signal).reshape(*shape,len(TAGS0)),
      deletion=np.concatenate(effects,axis=1).reshape(*shape,len(TAGS),2),
      dominant=np.stack(dominants,axis=1).reshape(*shape,len(TOPS),2))
def quality(h):
 assert h['identity'].shape==h['doc'].shape==h['target'].shape==h['sign'].shape==h['endpoint'].shape
 assert np.all((h['sign']>=-1)&(h['sign']<=1))
 assert np.all((h['doc']>=0)&(h['doc']<30000))
 assert h['scaffold'].min()>=-1 and h['scaffold'].max()<1000000
 assert h['identity'].min()>=0 and h['identity'].max()<len(h['scaffold'])<1000000
def run():
 assert ON_CX3
 start=time.time();valid=checks()
 h,history=panel.verified();quality(h);families()
 w=read(panel.WIDE,'identity_group')['identity_group'];assert w.max()<len(h['scaffold'])
 ct,trace=shuffle(h);pieces=offsets(h)
 neighbors=read(NEIGHBORS,'donors','query',*[k+'_'+suffix for k in ('binary','stereo','features','core')for suffix in ('id','sim')])
 np.testing.assert_array_equal(neighbors['donors'],np.arange(len(w)))
 np.testing.assert_array_equal(neighbors['query'],len(w)+np.arange(N))
 controls=read(UNION,'packed','reverse','eligible');ids=controls['packed']
 np.testing.assert_array_equal(controls['eligible'],h['eligible'])
 assert ids.shape==(N,99)
 validate(ids,h['eligible'],pad=True)
 bodies={};allowed=np.flatnonzero(valid)
 log('registered historical evidence',trace)
 for j in range(0,len(allowed),96):
  rows=allowed[j:j+96]
  block=evaluate(h,w,neighbors,ct,ids,pieces,rows)
  if j==0:
   for trial in (np.array([7]),np.array([2,17,7,19,2])):
    single=evaluate(h,w,neighbors,ct,ids,pieces,rows[trial])
    for name,val in block.items():np.testing.assert_array_equal(single[name],val[trial])
  for name,val in block.items():
   if name not in bodies:bodies[name]=np.full((N,*val.shape[1:]),-1 if name=='dominant'else 0,val.dtype)
   if name=='dominant':assert np.all(val[ids[rows]<0]==-1)
   else:assert not np.any(val[ids[rows]<0])and np.isfinite(val).all()
   bodies[name][rows]=val
  if j%3072==0:log('tested programme dependence',j+len(rows),round(time.time()-start,2))
 path=compressed(PACK,**controls,**bodies,present=valid,fields=np.array(TAGS0),groups=np.array(TAGS),identities=np.array(TOPS))
 done(RECEIPT.stem,[path],code={k:sha(HERE/(k+'.py'))for k in SOURCE},inputs=PINS,selection=trace,
      held_labels=0,origin='C/P23 historical training only',active_queries=int(valid.sum()),numeric=0,
      neutral_excluded=int((~valid).sum()),pairs=int((ids[valid]>=0).sum()),seconds=time.time()-start)
 log('programme deletion ready',sha(path))
def fixture():
 rng=np.random.default_rng(SEED)
 count=1200;n=53
 identity=np.repeat(np.arange(count),4)
 h=dict(identity=identity,doc=rng.integers(0,18,len(identity)),sign=rng.integers(-1,2,len(identity)),
       endpoint=rng.integers(0,2,len(identity)),target=rng.integers(0,18,len(identity)),scaffold=rng.integers(-1,105,count))
 quality(h);mapped,checks0=shuffle(h)
 w=rng.integers(0,count,2700);neighbor={}
 for k in ('binary','stereo','features','core'):
  shape=(n,2,128)if k=='binary'else(n,48)
  neighbor[k+'_id']=rng.integers(0,len(w),shape)
  neighbor[k+'_sim']=np.sort(rng.random(shape),axis=-1)[...,::-1]
 addr=np.broadcast_to(np.r_[np.arange(18),-1],(n,19))
 row=np.arange(n);table=offsets(h)
 one=evaluate(h,w,neighbor,mapped,addr,table,row)
 for t in (np.array([2]),np.array([5,7,1,8,22,1,4])):
  two=evaluate(h,w,neighbor,mapped,addr,table,t)
  for key,val in one.items():np.testing.assert_array_equal(val[t],two[key])
 assert not one['signal'][:,-1].any()and not one['deletion'][:,-1].any()and (one['dominant'][:,-1]==-1).all()
 # Scalar check on one query, repeated aliases, duplicate measurements.
 q,m,v=chemistry(neighbor,w,row[:1]);votes={}
 for x,a in zip(m,v):
  first,z=table[x];base=a/z**.42
  pos=[j for j in range(first,first+z)if h['target'][j]==4 and h['sign'][j]==1]
  for j in pos:
   d=h['doc'][j];votes[d]=votes.get(d,0.)+base/len(pos)
 masses=sorted(votes.values(),reverse=True)
 np.testing.assert_allclose(np.log1p(2500.*np.array([masses[0],sum(masses[1:])])),
      one['deletion'][0,4,:2,0],rtol=1.e-6)
 assert (one['deletion'][...,0]!=one['deletion'][...,1]).any()
 log('counterfactual scalar, singleton and repetition checks passed',checks0)
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 else:run()
