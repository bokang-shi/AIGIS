"""Separate, zero-refit transfer from the earlier ranking models to later archived molecules."""
from bank18 import *
import compute18 as c
import learn18 as tr
import gc
from aigis.phase17.studies import advance
from pathlib import Path
R17=R.parent/'phase17_2026-12-20/core'
R15=R.parent/'phase15_promotion_2026-12-20/witness/full/history.npz'
MAN={
 'guard':(R/'fixed/winner/identity_guard.npz','bba0f435eceaf452c012d00f0aba835c4be8b6134a72386a67b8b2463ea6f5db'),
 'packet':(R17/'joint_response/adapt_views.npz','cead5b828912068fae4bc3b38f856eeebc768c8d154618f9c3f98711662b75a5'),
 'contrasts':(R17/'episodes/adapt_views-peer.npz','52ee8c8ec91c3626196298b446806d30e1219554e5d89fae63ac41d3f63d546f'),
 'geometry':(CORE/'posterior/start_solo.npz','7b2be6ca4062c48c4ce61c327fda097a4f8fba857ecb868b6a2011c43d967627'),
 'molecules':(R15,'8ece33c3e916b17dcbffc28f8af22f2b77bf83f988b28b75d6369531ea86cbfc')}
S=slice(0,OFFSET)
def inputs():
 assert LOCAL and SCOPE=='publication'
 def get(k,*keys):
  p,h=MAN[k];assert sha(p)==h
  return read(p,*keys)
 v=get('geometry','ids','value')
 q=get('packet','ids','available')
 a=get('contrasts','ids','binary_study','binary_compound','potency_study','potency_compound')
 g=get('guard','flag')['flag']
 assert np.array_equal(v['ids'][S],q['ids'][:,:WIDTH])and np.array_equal(q['ids'],a['ids'])
 assert g.shape==(OFFSET,2) and g.sum()==1
 fp=get('molecules','fp','fold','group')
 z=bank()
 assert np.array_equal(fp['fp'][OFFSET:],z['fp'])
 assert np.array_equal(fp['fold'][OFFSET:],z['fold'])
 assert not np.intersect1d(fp['group'][S],z['groups']).size
 def digest(x):return np.array([hashlib.sha256(r[0].tobytes()).hexdigest()for r in x])
 conflict=np.isin(digest(fp['fp'][S]),digest(z['fp']))
 native=v['ids'][S];elig=q['available'][:,:WIDTH]&(native>=0)
 valid=elig.all(1)&~g.any(1)&~conflict
 assert len(valid)==OFFSET and valid.sum()>11000
 m=read(CORE/'devpanel.npz','dist','ids','fold')
 assert np.array_equal(m['ids'][S],native)and np.array_equal(m['fold'],fp['fold'])
 near=m['dist'][S].max(1)
 active=.55*a['binary_study'][:,:WIDTH]+.45*a['binary_compound'][:,:WIDTH]
 quant=.5*a['potency_study'][:,:WIDTH]+.5*a['potency_compound'][:,:WIDTH]
 act,rank=v['value'][S].transpose(2,0,1)
 ix=np.where(valid)[0]
 adv=advance(active[ix],quant[ix],near[ix],act[ix],rank[ix],elig[ix],.68)
 assert np.isfinite(adv).all()
 shift=np.zeros_like(rank);shift[ix]=adv
 stamp('exclusions',int(conflict.sum()),int(g.sum()),int((~elig.all(1)).sum()),len(ix))
 return dict(q=ix,native=native,fold=fp['fold'][S],activation=act,ranking=rank,boost=shift,fp=fp['fp'][S],elig=elig,conflict=conflict,alert=g.any(1))
def roster(z,ident):
 witness=read(PHYS/'index.npz','pointer','ids')
 count=1401655;idx=witness['ids']
 roles=np.repeat(np.arange(TT*7,dtype='i4'),np.diff(witness['pointer']))
 keys=(roles//7).astype('i8')*count+idx
 unique,j=np.unique(keys,return_inverse=True)
 flags=np.zeros(len(unique),'u1');np.bitwise_or.at(flags,j.ravel(),(1<<(roles%7)).astype('u1'))
 del j,keys,roles
 elig=np.zeros(OFFSET,bool);elig[ident]=True
 decode=np.full(OFFSET,-1,'i4');decode[ident]=np.arange(len(ident))
 n=len(ident)*WIDTH
 refs=np.zeros((n,7,PICK),dtype='i4');wts=np.zeros_like(refs,'f');masks=np.zeros_like(refs,'u1');total=np.zeros((n,7),'u1')
 visited=np.zeros(n,'i1')
 for k in range(64):
  p=PHYS/'dev'/('v%03d.npz'%k);a=read(p)
  q,b=np.divmod(a['coord'],WIDTH)
  use=np.where(q<OFFSET)[0];use=use[elig[q[use]]]
  q,b=q[use],b[use]
  code=decode[q]*WIDTH+b;visited[code]+=1
  rr=a['ref'][use];s=a['similarity'][use]
  r=rr[:,:,:PICK];refs[code]=r;wts[code]=s[:,:,:PICK];total[code]=(rr>=0).sum(2)
  i,j,w=np.where(r>=0)
  x=z['native'][q[i],b[i]].astype('i8')*count+r[i,j,w]
  u=np.searchsorted(unique,x)
  assert np.array_equal(unique[u],x)
  bit=flags[u]
  assert ((bit>>j)&1).all()
  masks[code[i],j,w]=bit
 assert (visited==1).all()
 return refs,wts,masks,total
def source_hashes():
 m=bind('bank')
 for f,h in m['historical'].items():assert sha(CORE/f)==h
 body=bind('geometry');assert body['build']['sha_cpp']==sha(c.CPP)
 assert sha(HERE/'learn18.py')==bind('estimate_integrated_0')['code']
 return {k:sha(stampfile(k))for k in ('geometry','bank','study')}
def models(mode,fold):
 k='estimate_'+mode+'_'+str(fold)
 assert sha(stampfile(k))==load(stampfile('study'))['checks'][k]
 b=bind(k);p=ROOT/'models'/(k+'.npz')
 z=read(p,'features',*['model_'+h+'_'+str(seed)for h in tr.HEADS for seed in tr.SEEDS])
 return z['features'],{h:[tr.lgb.Booster(model_str=z['model_'+h+'_'+str(seed)].item().decode('utf8'))for seed in tr.SEEDS]for h in tr.HEADS}
def run(probe):
 t=time.time();sources=source_hashes();z=inputs()
 ind=z['q'][::69]if probe else z['q']
 if not probe and stampfile('projection_later').exists():bind('projection_later');return
 refs,wts,masks,total=roster(z,ind)
 stamp('roster',len(ind),round(time.time()-t,1))
 op,meta=c.kernel()
 assert meta==load(stampfile('geometry'))['build']
 arrays=[np.load(f,mmap_mode='r')for f in BANKS]
 summaries=[];out={};receipts=[]
 for f in range(4):
  member=np.flatnonzero(z['fold'][ind]==f)
  key='delivery_fold_'+str(f)
  if not probe and stampfile(key).exists():bind(key);receipts.append(key);continue
  q=ind[member]
  cells=(member[:,None]*WIDTH+np.arange(WIDTH)).ravel()
  data=np.empty((len(cells),6,c.N),'f');delta=0.;occ=np.zeros(2)
  order=np.argsort(z['native'][q].ravel(),kind='stable')
  for block in range(0,len(order),4096):
   i=order[block:block+4096];j=cells[i]
   val=np.empty((len(i),6,c.N),'f');drift=np.zeros(3,'d')
   args=[q[i//WIDTH].astype('i4'),z['fp'],*arrays,refs[j],masks[j],wts[j],val,drift]
   assert all(k.flags.c_contiguous for k in args)
   result=op(len(i),*(x.ctypes.data for x in args))
   assert result==0 and drift[0]<5.e-7,(result,drift)
   data[i]=val;delta=max(delta,drift[0]);occ+=drift[1:]
  stamp('projection',f,len(q),delta,round(time.time()-t,1))
  old={k:z[k][q]for k in ('native','activation','ranking','boost')}
  a=dict(scores=wts[cells],count=total[cells]);out={}
  for mode in tr.MODES:
   if probe and mode not in ('nearest','integrated'):continue
   features,trees=models(mode,f)
   x,cols=tr.design(old,data,a,mode)
   assert np.array_equal(features,cols)
   for head in tr.HEADS:
    predictions=[model.predict(x,raw_score=True,num_threads=2).reshape(-1,WIDTH)for model in trees[head]]
    logits=np.mean(predictions,axis=0)
    assert np.isfinite(logits).all()
    out[mode+'__'+head]=logits.astype('f')
   stamp('transfer',f,mode,round(time.time()-t,1))
   del x,trees;gc.collect()
  if not probe:
   p=ROOT/'delivery'/(key+'.npz');compressed(p,q=q,**old,**out)
   archive(key,[p],source=sha(Path(__file__)),inputs=sources,registration={k:v[1]for k,v in MAN.items()},build=meta,
       places=len(cells),fold=f,drift=delta,collapsed=int(occ[0]),conflicts=int(occ[1]),protocol=sha(HERE/'TRANSFER.md'))
   receipts.append(key)
  del data;gc.collect()
 if not probe:
  p=ROOT/'delivery/index.npz';compressed(p,**{k:z[k]for k in ('q','fold','elig','alert','conflict')})
  archive('projection_later',[p],parts={k:sha(stampfile(k))for k in receipts},time_s=time.time()-t,code=sha(Path(__file__)))
if __name__=='__main__':run('--probe'in sys.argv)
